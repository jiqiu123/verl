# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stage 2 (PR #2) primitives: offload-aware bounded staging, borrow leases & spawn writer isolation.

Provides three composable building blocks that address host-RAM peak and GIL/CPU contention
during large-model (8B-70B+) async checkpointing:
  1. NodeMemoryAdmissionController: cgroup v2 / host memory-aware admission with cold-start
     small pool, dual-watermark expansion/contraction, and strict byte budget enforcement.
  2. OffloadBorrowRegistry & ReadOnlyBorrowLease: versioned read-only borrow leases for
     CPU-offloaded FSDP tensors with a 4-sequence-point synchronization fence preventing
     in-place offload/reshard/optimizer mutation races.
  3. IsolatedSpawnWriter: dedicated ``spawn`` child process (``os.nice(19)`` + optional CPU
     affinity) receiving tensor trees (including ``DTensor`` specs) via explicit anonymous
     shared-memory FDs (``memfd_create`` / unlinked ``/dev/shm``) with zero-copy CUDA->memfd
     D2H so ``torch.save``, ``fsync``, and SHA-256 hashing run completely outside the training GIL.
"""

from __future__ import annotations

import copy
import ctypes
import gc
import json
import mmap
import multiprocessing as mp
import os
import pickle
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from multiprocessing import reduction
from typing import Any, Callable, Optional

import torch

from verl.workers.engine.checkpoint_lifecycle import (
    FileArtifactEntry,
    SaveStage,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_dir,
    fsync_file,
)

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover
    DTensor = None  # type: ignore[assignment]


def read_cgroup_v2_memory_stats(cgroup_dir: str = "/sys/fs/cgroup") -> dict[str, Optional[int]]:
    """Read real Linux cgroup v2 memory accounting files (None when unavailable or 'max')."""

    def _read_int(name: str) -> Optional[int]:
        path = os.path.join(cgroup_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                raw = f.read().strip()
            if not raw or raw == "max":
                return None
            return int(raw)
        except (OSError, ValueError):
            return None

    return {
        "current_bytes": _read_int("memory.current"),
        "max_bytes": _read_int("memory.max"),
        "high_bytes": _read_int("memory.high"),
        "peak_bytes": _read_int("memory.peak"),
    }


def read_host_mem_available_bytes() -> Optional[int]:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


@dataclass(frozen=True)
class AdmissionGrant:
    grant_id: int
    reserved_bytes: int
    wait_ms: float
    pool_limit_bytes: int


class NodeMemoryAdmissionController:
    """Bounded staging byte-budget controller with cold-start small pool and dual-watermark scaling."""

    def __init__(
        self,
        *,
        initial_pool_bytes: int,
        max_pool_bytes: int,
        headroom_bytes: int = 256 * 1024 * 1024,
        low_watermark_ratio: float = 0.65,
        high_watermark_ratio: float = 0.85,
        cgroup_dir: str = "/sys/fs/cgroup",
        memory_probe_fn: Optional[Callable[[], tuple[Optional[int], Optional[int]]]] = None,
    ):
        if initial_pool_bytes <= 0 or max_pool_bytes < initial_pool_bytes:
            raise ValueError(f"Invalid pool bounds: initial={initial_pool_bytes}, max={max_pool_bytes}")
        if not (0.0 < low_watermark_ratio < high_watermark_ratio <= 1.0):
            raise ValueError("Require 0 < low_watermark_ratio < high_watermark_ratio <= 1")

        self.initial_pool_bytes = initial_pool_bytes
        self.max_pool_bytes = max_pool_bytes
        self.headroom_bytes = headroom_bytes
        self.low_watermark_ratio = low_watermark_ratio
        self.high_watermark_ratio = high_watermark_ratio
        self.cgroup_dir = cgroup_dir
        self._memory_probe_fn = memory_probe_fn

        self._cond = threading.Condition()
        self._current_pool_limit = initial_pool_bytes
        self._reserved_bytes = 0
        self._peak_reserved_bytes = 0
        self._next_grant_id = 1
        self._active_grants: dict[int, int] = {}

    @property
    def reserved_bytes(self) -> int:
        with self._cond:
            return self._reserved_bytes

    @property
    def peak_reserved_bytes(self) -> int:
        with self._cond:
            return self._peak_reserved_bytes

    @property
    def current_pool_limit(self) -> int:
        with self._cond:
            return self._current_pool_limit

    def _probe_usage_ratio(self) -> tuple[Optional[float], Optional[int]]:
        if self._memory_probe_fn is not None:
            cur, lim = self._memory_probe_fn()
            if cur is not None and lim is not None and lim > 0:
                return cur / lim, max(0, lim - cur)
            return None, None
        stats = read_cgroup_v2_memory_stats(self.cgroup_dir)
        cur, lim = stats["current_bytes"], stats["max_bytes"]
        if cur is not None and lim is not None and lim > 0:
            return cur / lim, max(0, lim - cur)
        avail = read_host_mem_available_bytes()
        return None, avail

    def _adjust_pool_limit_locked(self, requested_bytes: int) -> None:
        ratio, free_bytes = self._probe_usage_ratio()
        if ratio is not None and ratio >= self.high_watermark_ratio:
            self._current_pool_limit = max(self.initial_pool_bytes, self._current_pool_limit // 2)
            return
        if ratio is None or ratio <= self.low_watermark_ratio:
            needed = self._reserved_bytes + requested_bytes
            if needed > self._current_pool_limit:
                safe_cap = self.max_pool_bytes
                if free_bytes is not None:
                    safe_cap = min(safe_cap, max(self.initial_pool_bytes, free_bytes - self.headroom_bytes))
                self._current_pool_limit = min(safe_cap, max(self._current_pool_limit * 2, needed))

    def acquire(self, num_bytes: int, timeout_s: Optional[float] = None) -> AdmissionGrant:
        if num_bytes <= 0:
            raise ValueError(f"num_bytes must be positive, got {num_bytes}")
        if num_bytes > self.max_pool_bytes:
            raise MemoryError(
                f"Single staging request ({num_bytes} B) exceeds max_pool_bytes ({self.max_pool_bytes} B)"
            )

        t0 = time.monotonic_ns()
        deadline = None if timeout_s is None else (time.monotonic() + timeout_s)
        with self._cond:
            while True:
                self._adjust_pool_limit_locked(num_bytes)
                if self._reserved_bytes + num_bytes <= self._current_pool_limit:
                    gid = self._next_grant_id
                    self._next_grant_id += 1
                    self._reserved_bytes += num_bytes
                    self._active_grants[gid] = num_bytes
                    if self._reserved_bytes > self._peak_reserved_bytes:
                        self._peak_reserved_bytes = self._reserved_bytes
                    wait_ms = (time.monotonic_ns() - t0) / 1e6
                    return AdmissionGrant(
                        grant_id=gid,
                        reserved_bytes=num_bytes,
                        wait_ms=wait_ms,
                        pool_limit_bytes=self._current_pool_limit,
                    )
                remaining = None if deadline is None else (deadline - time.monotonic())
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for {num_bytes} B staging budget "
                        f"(reserved={self._reserved_bytes}, limit={self._current_pool_limit})"
                    )
                self._cond.wait(timeout=remaining)

    def release(self, grant: AdmissionGrant) -> None:
        with self._cond:
            held = self._active_grants.pop(grant.grant_id, None)
            if held is not None:
                self._reserved_bytes -= held
                self._cond.notify_all()


@dataclass
class ReadOnlyBorrowLease:
    """Versioned read-only borrow handle over a CPU-offloaded tensor."""

    lease_id: int
    key: str
    version: int
    tensor: torch.Tensor
    copied_on_write: bool = False
    released: bool = False


class OffloadBorrowRegistry:
    """Coordinates read-only offload borrow leases with a strict 4-sequence-point write fence.

    Sequence points:
      SP1 (begin_borrow):  Acquire read-only borrow lease pinned to current tensor ``version``.
      SP2 (before_mutate): Before any offload/reshard/optimizer in-place write on ``key``, either
                           block until active leases release OR materialize a copy-on-write clone
                           for active leases so the mutator never corrupts in-flight snapshots.
      SP3 (release_lease): Release borrow lease and wake any blocked mutators.
      SP4 (commit_mutate): Monotonically advance ``version`` so stale leases can never alias.
    """

    def __init__(self, *, allow_cow_fallback: bool = False):
        self.allow_cow_fallback = allow_cow_fallback
        self._cond = threading.Condition()
        self._versions: dict[str, int] = {}
        self._active_leases: dict[str, dict[int, ReadOnlyBorrowLease]] = {}
        self._next_lease_id = 1
        self.borrow_count = 0
        self.fence_wait_count = 0
        self.cow_fallback_count = 0

    def current_version(self, key: str) -> int:
        with self._cond:
            return self._versions.get(key, 0)

    def begin_borrow(self, key: str, tensor: torch.Tensor) -> ReadOnlyBorrowLease:
        """SP1: Borrow a CPU-resident tensor read-only at its current version."""
        if tensor.is_cuda:
            raise ValueError(f"Cannot create CPU offload borrow lease for CUDA tensor {key}")
        with self._cond:
            ver = self._versions.get(key, 0)
            lid = self._next_lease_id
            self._next_lease_id += 1
            self.borrow_count += 1
            lease = ReadOnlyBorrowLease(lease_id=lid, key=key, version=ver, tensor=tensor.detach())
            self._active_leases.setdefault(key, {})[lid] = lease
            return lease

    def release_lease(self, lease: ReadOnlyBorrowLease) -> None:
        """SP3: Release an active read-only borrow lease and wake any fenced mutators."""
        with self._cond:
            if lease.released:
                return
            lease.released = True
            leases = self._active_leases.get(lease.key)
            if leases is not None:
                leases.pop(lease.lease_id, None)
                if not leases:
                    self._active_leases.pop(lease.key, None)
                    self._cond.notify_all()

    def before_mutate(self, key: str, timeout_s: Optional[float] = None) -> int:
        """SP2: Fence before any in-place offload/reshard/optimizer update on ``key``."""
        deadline = None if timeout_s is None else (time.monotonic() + timeout_s)
        with self._cond:
            leases = self._active_leases.get(key)
            if leases:
                if self.allow_cow_fallback:
                    for lease in leases.values():
                        if not lease.copied_on_write:
                            lease.tensor = lease.tensor.detach().clone()
                            lease.copied_on_write = True
                            self.cow_fallback_count += 1
                    self._active_leases.pop(key, None)
                else:
                    self.fence_wait_count += 1
                    while self._active_leases.get(key):
                        remaining = None if deadline is None else (deadline - time.monotonic())
                        if remaining is not None and remaining <= 0:
                            raise TimeoutError(f"Write fence timed out waiting for active borrow leases on {key}")
                        self._cond.wait(timeout=remaining)
            new_ver = self._versions.get(key, 0) + 1
            self._versions[key] = new_ver
            return new_ver


# ---- Zero-copy anonymous shared-memory (memfd / unlinked /dev/shm) tree packing ----

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


def _dtype_to_name(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def _create_anon_shm_fd(name: str) -> int:
    """Create an anonymous shared-memory FD (memfd_create with unlinked /dev/shm fallback)."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name)
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        memfd_fn = getattr(libc, "memfd_create", None)
        if memfd_fn is not None:
            memfd_fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
            memfd_fn.restype = ctypes.c_int
            fd = memfd_fn(name.encode("utf-8"), 0)
            if fd >= 0:
                return fd
    except OSError:
        pass
    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    fd, path = tempfile.mkstemp(prefix=f"{name}_", dir=shm_dir)
    os.unlink(path)
    return fd


@dataclass(frozen=True)
class _MemfdTensorRef:
    """Placeholder in pickled skeleton pointing into a packed anonymous SHM buffer."""

    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    dtensor_spec_bytes: Optional[bytes] = None


def estimate_tree_tensor_bytes(obj: Any) -> int:
    """Compute exact byte footprint of all tensor leaves (including DTensor local shards)."""
    if DTensor is not None and isinstance(obj, DTensor):
        lt = obj._local_tensor
        return lt.numel() * lt.element_size()
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(estimate_tree_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(estimate_tree_tensor_bytes(v) for v in obj)
    return 0


def _pack_tree_to_memfd(
    obj: Any,
    copy_stream: Optional[torch.cuda.Stream] = None,
    borrow_registry: Optional[OffloadBorrowRegistry] = None,
    borrow_prefix: str = "",
) -> tuple[int, int, bytes, list[ReadOnlyBorrowLease]]:
    """Pack an arbitrary nested state_dict (including DTensors) into an anonymous SHM FD.

    GPU tensors are copied directly from CUDA -> memfd pages via ``copy_stream`` without
    allocating an intermediate CPU tensor. CPU tensors optionally acquire a versioned
    ``ReadOnlyBorrowLease`` during packing to prevent concurrent offload/mutation races.
    """
    tensors_to_copy: list[tuple[torch.Tensor, int, int]] = []
    leases: list[ReadOnlyBorrowLease] = []
    cursor = 0

    def _visit(node: Any, path: str) -> Any:
        nonlocal cursor
        if DTensor is not None and isinstance(node, DTensor):
            local_t = node._local_tensor.detach()
            if not local_t.is_cuda and borrow_registry is not None:
                lease = borrow_registry.begin_borrow(path, local_t)
                leases.append(lease)
                local_t = lease.tensor
            if not local_t.is_contiguous():
                local_t = local_t.contiguous()
            nbytes = local_t.numel() * local_t.element_size()
            # Align each tensor start to 64 bytes for clean SIMD/DMA alignment
            aligned = (cursor + 63) & ~63
            ref = _MemfdTensorRef(
                offset=aligned,
                nbytes=nbytes,
                dtype=_dtype_to_name(local_t.dtype),
                shape=tuple(local_t.shape),
                dtensor_spec_bytes=pickle.dumps(node._spec),
            )
            if nbytes > 0:
                tensors_to_copy.append((local_t, aligned, nbytes))
            cursor = aligned + nbytes
            return ref
        if isinstance(node, torch.Tensor):
            if type(node).__name__ == "ShardedTensor":
                return copy.deepcopy(node.detach())
            t = node.detach()
            if not t.is_cuda and borrow_registry is not None:
                lease = borrow_registry.begin_borrow(path, t)
                leases.append(lease)
                t = lease.tensor
            if not t.is_contiguous():
                t = t.contiguous()
            nbytes = t.numel() * t.element_size()
            aligned = (cursor + 63) & ~63
            ref = _MemfdTensorRef(
                offset=aligned,
                nbytes=nbytes,
                dtype=_dtype_to_name(t.dtype),
                shape=tuple(t.shape),
                dtensor_spec_bytes=None,
            )
            if nbytes > 0:
                tensors_to_copy.append((t, aligned, nbytes))
            cursor = aligned + nbytes
            return ref
        if isinstance(node, OrderedDict):
            return OrderedDict((k, _visit(v, f"{path}.{k}")) for k, v in node.items())
        if isinstance(node, dict):
            return {k: _visit(v, f"{path}.{k}") for k, v in node.items()}
        if isinstance(node, list):
            return [_visit(v, f"{path}[{i}]") for i, v in enumerate(node)]
        if isinstance(node, tuple):
            return tuple(_visit(v, f"{path}[{i}]") for i, v in enumerate(node))
        if isinstance(node, (int, float, bool, str, bytes, type(None))):
            return node
        return copy.deepcopy(node)

    skeleton = _visit(obj, borrow_prefix or "root")
    skeleton_bytes = pickle.dumps(skeleton)
    total_bytes = max(64, cursor)

    fd = _create_anon_shm_fd(f"verl_ckpt_stage_{os.getpid()}")
    os.ftruncate(fd, total_bytes)
    mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
    mm_u8 = None
    dst_view = None
    try:
        mm_u8 = torch.frombuffer(mm, dtype=torch.uint8)
        used_cuda_stream = False
        for src, off, nbytes in tensors_to_copy:
            dst_view = mm_u8[off : off + nbytes].view(src.dtype).reshape(src.shape)
            if src.is_cuda and copy_stream is not None:
                with torch.cuda.stream(copy_stream):
                    dst_view.copy_(src, non_blocking=True)
                used_cuda_stream = True
            else:
                dst_view.copy_(src, non_blocking=False)
        if used_cuda_stream and copy_stream is not None:
            copy_event = torch.cuda.Event()
            copy_event.record(copy_stream)
            copy_event.synchronize()
    except Exception:
        dst_view = None
        mm_u8 = None
        gc.collect()
        if not mm.closed:
            mm.close()
        os.close(fd)
        if borrow_registry is not None:
            for lease in leases:
                borrow_registry.release_lease(lease)
        raise
    finally:
        dst_view = None
        mm_u8 = None
        gc.collect()
        if not mm.closed:
            mm.close()

    # All bytes are now isolated inside the memfd kernel pages; borrow leases can be released immediately!
    if borrow_registry is not None:
        for lease in leases:
            borrow_registry.release_lease(lease)
    return fd, total_bytes, skeleton_bytes, leases


def _reconstruct_tree_from_memfd(skeleton: Any, mm: mmap.mmap) -> Any:
    """Reconstruct nested state_dict (including DTensors) zero-copy with independent per-tensor storages."""
    if isinstance(skeleton, _MemfdTensorRef):
        dt = _DTYPE_BY_NAME[skeleton.dtype]
        if skeleton.nbytes == 0:
            t = torch.empty(skeleton.shape, dtype=dt)
        else:
            numel = 1
            for dim in skeleton.shape:
                numel *= dim
            t = torch.frombuffer(mm, dtype=dt, count=numel, offset=skeleton.offset).reshape(skeleton.shape)
        if skeleton.dtensor_spec_bytes is not None:
            if DTensor is None:
                raise RuntimeError("DTensor unavailable in spawn writer process")
            spec = pickle.loads(skeleton.dtensor_spec_bytes)
            return DTensor.__new__(DTensor, t, spec, requires_grad=False)
        return t
    if isinstance(skeleton, OrderedDict):
        return OrderedDict((k, _reconstruct_tree_from_memfd(v, mm)) for k, v in skeleton.items())
    if isinstance(skeleton, dict):
        return {k: _reconstruct_tree_from_memfd(v, mm) for k, v in skeleton.items()}
    if isinstance(skeleton, list):
        return [_reconstruct_tree_from_memfd(v, mm) for v in skeleton]
    if isinstance(skeleton, tuple):
        return tuple(_reconstruct_tree_from_memfd(v, mm) for v in skeleton)
    return skeleton


def _spawn_writer_loop(
    cmd_conn,
    nice_value: int,
    cpu_affinity: Optional[list[int]],
    barrier_entered_event,
    barrier_release_event,
) -> None:
    """Dedicated low-priority background persistence process (zero training GIL impact)."""
    try:
        if nice_value > 0:
            os.nice(nice_value)
    except OSError:
        pass
    if cpu_affinity:
        try:
            os.sched_setaffinity(0, set(cpu_affinity))
        except OSError:
            pass

    actual_nice = os.getpriority(os.PRIO_PROCESS, 0)
    cmd_conn.send({"type": "READY", "pid": os.getpid(), "nice": actual_nice})

    epoch_written_paths: dict[str, list[str]] = {}
    epoch_errors: dict[str, tuple[str, str, str, str]] = {}

    while True:
        msg = cmd_conn.recv()
        if msg is None or msg.get("type") == "SHUTDOWN":
            break

        mtype = msg.get("type")

        if mtype == "WRITE_ARTIFACT":
            fd = reduction.recv_handle(cmd_conn)
            attempt_id = msg["attempt_id"]
            grant_id = msg["grant_id"]
            total_bytes = msg["total_bytes"]
            save_path = msg["save_path"]
            stage_label = msg["stage_label"]
            skeleton_bytes = msg["skeleton_bytes"]

            try:
                if barrier_entered_event is not None:
                    barrier_entered_event.set()
                if barrier_release_event is not None:
                    barrier_release_event.wait(timeout=120)

                if attempt_id not in epoch_errors:
                    mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
                    reconstructed = None
                    skeleton = None
                    try:
                        skeleton = pickle.loads(skeleton_bytes)
                        reconstructed = _reconstruct_tree_from_memfd(skeleton, mm)
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        torch.save(reconstructed, save_path)
                        fsync_file(save_path)
                    finally:
                        reconstructed = None
                        skeleton = None
                        gc.collect()
                        mm.close()
                    epoch_written_paths.setdefault(attempt_id, []).append(save_path)
            except Exception as exc:  # noqa: BLE001
                epoch_errors.setdefault(
                    attempt_id,
                    (type(exc).__name__, str(exc), traceback.format_exc(), stage_label),
                )
            finally:
                os.close(fd)
                gc.collect()
                cmd_conn.send({"type": "ARTIFACT_DONE", "attempt_id": attempt_id, "grant_id": grant_id})

        elif mtype == "FINALIZE_EPOCH":
            attempt_id = msg["attempt_id"]
            local_path = msg["local_path"]
            staging_root = msg["staging_root"]
            run_id = msg["run_id"]
            global_step = msg["global_step"]
            role = msg["role"]
            rank = msg["rank"]
            world_size = msg["world_size"]
            storage_domain = msg["storage_domain"]
            fg_freeze_ms = msg["fg_freeze_ms"]
            backpressure_ms = msg["backpressure_ms"]
            prewritten_paths = list(msg.get("prewritten_paths", ()))
            json_files = msg.get("json_files", ())

            written = prewritten_paths + epoch_written_paths.pop(attempt_id, [])
            err_info = epoch_errors.pop(attempt_id, None)

            try:
                if err_info is not None:
                    err_type, err_msg, err_tb, failed_stage = err_info
                    rec = WorkerSaveReceipt(
                        run_id=run_id,
                        attempt_id=attempt_id,
                        global_step=global_step,
                        role=role,
                        rank=rank,
                        world_size=world_size,
                        storage_domain=storage_domain,
                        stage=SaveStage.FAILED,
                        files=(),
                        fg_freeze_ms=fg_freeze_ms,
                        backpressure_ms=backpressure_ms,
                        persisted_ts_ns=time.monotonic_ns(),
                        error_type=err_type,
                        error_message=err_msg,
                        remote_traceback=err_tb,
                        failed_stage=failed_stage,
                    )
                else:
                    os.makedirs(local_path, exist_ok=True)
                    for jpath, jpayload in json_files:
                        os.makedirs(os.path.dirname(jpath), exist_ok=True)
                        with open(jpath, "w", encoding="utf-8") as f:
                            json.dump(jpayload, f, ensure_ascii=False, indent=4)
                            f.flush()
                            os.fsync(f.fileno())
                        written.append(jpath)

                    fsync_dir(local_path)
                    seen: set[str] = set()
                    artifacts: list[FileArtifactEntry] = []
                    for p in written:
                        if p not in seen and os.path.isfile(p):
                            seen.add(p)
                            artifacts.append(compute_file_artifact(p, staging_root))
                    rec = WorkerSaveReceipt(
                        run_id=run_id,
                        attempt_id=attempt_id,
                        global_step=global_step,
                        role=role,
                        rank=rank,
                        world_size=world_size,
                        storage_domain=storage_domain,
                        stage=SaveStage.PERSISTED,
                        files=tuple(artifacts),
                        fg_freeze_ms=fg_freeze_ms,
                        backpressure_ms=backpressure_ms,
                        persisted_ts_ns=time.monotonic_ns(),
                    )
            except Exception as exc:  # noqa: BLE001
                rec = WorkerSaveReceipt(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    global_step=global_step,
                    role=role,
                    rank=rank,
                    world_size=world_size,
                    storage_domain=storage_domain,
                    stage=SaveStage.FAILED,
                    files=(),
                    fg_freeze_ms=fg_freeze_ms,
                    backpressure_ms=backpressure_ms,
                    persisted_ts_ns=time.monotonic_ns(),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    remote_traceback=traceback.format_exc(),
                    failed_stage="spawn_writer_finalize",
                )
            cmd_conn.send({"type": "RESULT", "receipt": rec.to_dict(), "writer_pid": os.getpid()})

        elif mtype == "WRITE_MEMFD":
            # Backwards-compatible single-dict path used by unit tests
            fd = reduction.recv_handle(cmd_conn)
            total_bytes = msg["total_bytes"]
            skeleton_bytes = msg["skeleton_bytes"]
            save_path = msg["save_path"]
            staging_root = msg["staging_root"]
            run_id = msg["run_id"]
            attempt_id = msg["attempt_id"]
            grant_id = msg["grant_id"]
            global_step = msg["global_step"]
            role = msg["role"]
            rank = msg["rank"]
            world_size = msg["world_size"]
            storage_domain = msg["storage_domain"]
            fg_freeze_ms = msg["fg_freeze_ms"]
            backpressure_ms = msg["backpressure_ms"]

            try:
                if barrier_entered_event is not None:
                    barrier_entered_event.set()
                if barrier_release_event is not None:
                    barrier_release_event.wait(timeout=60)

                mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
                reconstructed = None
                skeleton = None
                try:
                    skeleton = pickle.loads(skeleton_bytes)
                    reconstructed = _reconstruct_tree_from_memfd(skeleton, mm)
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save(reconstructed, save_path)
                    fsync_file(save_path)
                    fsync_dir(os.path.dirname(save_path))
                finally:
                    reconstructed = None
                    skeleton = None
                    gc.collect()
                    mm.close()

                art = compute_file_artifact(save_path, staging_root)
                rec = WorkerSaveReceipt(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    global_step=global_step,
                    role=role,
                    rank=rank,
                    world_size=world_size,
                    storage_domain=storage_domain,
                    stage=SaveStage.PERSISTED,
                    files=(art,),
                    fg_freeze_ms=fg_freeze_ms,
                    backpressure_ms=backpressure_ms,
                    persisted_ts_ns=time.monotonic_ns(),
                )
            except Exception as exc:  # noqa: BLE001
                rec = WorkerSaveReceipt(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    global_step=global_step,
                    role=role,
                    rank=rank,
                    world_size=world_size,
                    storage_domain=storage_domain,
                    stage=SaveStage.FAILED,
                    persisted_ts_ns=time.monotonic_ns(),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    remote_traceback=traceback.format_exc(),
                    failed_stage="spawn_writer_persist",
                )
            finally:
                os.close(fd)
                gc.collect()
            cmd_conn.send(
                {
                    "type": "RESULT",
                    "receipt": rec.to_dict(),
                    "grant_id": grant_id,
                    "writer_pid": os.getpid(),
                }
            )


class IsolatedSpawnWriter:
    """Manages an isolated ``spawn`` writer child process fed via bounded anonymous SHM FDs."""

    def __init__(
        self,
        *,
        admission: NodeMemoryAdmissionController,
        nice_value: int = 19,
        cpu_affinity: Optional[list[int]] = None,
        barrier_entered_event=None,
        barrier_release_event=None,
    ):
        self.admission = admission
        self._ctx = mp.get_context("spawn")
        self._parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        self._proc = self._ctx.Process(
            target=_spawn_writer_loop,
            args=(child_conn, nice_value, cpu_affinity, barrier_entered_event, barrier_release_event),
            daemon=True,
        )
        self._proc.start()
        child_conn.close()
        ready = self._parent_conn.recv()
        assert ready["type"] == "READY"
        self.writer_pid: int = ready["pid"]
        self.writer_nice: int = ready["nice"]

        self._lock = threading.Lock()
        self._active_grants: dict[int, AdmissionGrant] = {}
        self._epoch_callbacks: dict[str, Optional[Callable[[], None]]] = {}
        self._in_flight_epochs: set[str] = set()
        self._receipts: dict[str, WorkerSaveReceipt] = {}
        self._done_cond = threading.Condition(self._lock)
        self._reader_thread = threading.Thread(target=self._result_reader, daemon=True)
        self._reader_thread.start()

    def in_flight_count(self) -> int:
        with self._lock:
            return len(self._in_flight_epochs)

    def wait_for_slot(self, max_in_flight_epochs: int) -> float:
        t0 = time.monotonic_ns()
        with self._done_cond:
            while len(self._in_flight_epochs) >= max(1, max_in_flight_epochs):
                self._done_cond.wait(timeout=0.05)
        return (time.monotonic_ns() - t0) / 1e6

    def _result_reader(self) -> None:
        while True:
            try:
                if not self._parent_conn.poll(0.05):
                    if not self._proc.is_alive():
                        break
                    continue
                msg = self._parent_conn.recv()
            except (EOFError, OSError):
                break
            mtype = msg.get("type")
            if mtype == "ARTIFACT_DONE":
                gid = msg.get("grant_id")
                grant = None
                with self._lock:
                    grant = self._active_grants.pop(gid, None)
                if grant is not None:
                    self.admission.release(grant)
            elif mtype == "RESULT":
                rec = WorkerSaveReceipt.from_dict(msg["receipt"])
                gid = msg.get("grant_id")
                grant = None
                cb = None
                with self._done_cond:
                    self._receipts[rec.attempt_id] = rec
                    self._in_flight_epochs.discard(rec.attempt_id)
                    cb = self._epoch_callbacks.pop(rec.attempt_id, None)
                    if gid is not None:
                        grant = self._active_grants.pop(gid, None)
                    self._done_cond.notify_all()
                if cb is not None:
                    cb()
                if grant is not None:
                    self.admission.release(grant)

    def submit_epoch_artifacts(
        self,
        *,
        artifacts: list[tuple[str, str, Any]],
        local_path: str,
        staging_root: str,
        run_id: str,
        attempt_id: str,
        global_step: int,
        role: str = "actor",
        rank: int = 0,
        world_size: int = 1,
        storage_domain: str = "local",
        copy_stream: Optional[torch.cuda.Stream] = None,
        borrow_registry: Optional[OffloadBorrowRegistry] = None,
        prewritten_paths: list[str] | tuple[str, ...] = (),
        json_files: list[tuple[str, Any]] | tuple[tuple[str, Any], ...] = (),
        admission_timeout_s: Optional[float] = 120.0,
        epoch_wait_ms: float = 0.0,
        freeze_start_ns: Optional[int] = None,
    ) -> WorkerSaveReceipt:
        """Stream per-content artifacts (model, optim, extra) through bounded memfd pool to spawn writer."""
        t0 = freeze_start_ns if freeze_start_ns is not None else time.monotonic_ns()
        total_bp_ms = epoch_wait_ms

        with self._lock:
            self._in_flight_epochs.add(attempt_id)

        try:
            for stage_label, save_path, tree_obj in artifacts:
                est_bytes = max(64, estimate_tree_tensor_bytes(tree_obj))
                grant = self.admission.acquire(est_bytes, timeout_s=admission_timeout_s)
                total_bp_ms += grant.wait_ms
                fd: Optional[int] = None
                try:
                    fd, packed_bytes, skeleton_bytes, _leases = _pack_tree_to_memfd(
                        tree_obj,
                        copy_stream=copy_stream,
                        borrow_registry=borrow_registry,
                        borrow_prefix=f"{role}.{stage_label}",
                    )
                    with self._lock:
                        self._active_grants[grant.grant_id] = grant
                        self._parent_conn.send(
                            {
                                "type": "WRITE_ARTIFACT",
                                "attempt_id": attempt_id,
                                "grant_id": grant.grant_id,
                                "total_bytes": packed_bytes,
                                "save_path": save_path,
                                "stage_label": stage_label,
                                "skeleton_bytes": skeleton_bytes,
                            }
                        )
                        reduction.send_handle(self._parent_conn, fd, self.writer_pid)
                except Exception:
                    with self._lock:
                        self._active_grants.pop(grant.grant_id, None)
                    self.admission.release(grant)
                    raise
                finally:
                    if fd is not None:
                        os.close(fd)

            fg_freeze_ms = (time.monotonic_ns() - t0) / 1e6
            frozen = WorkerSaveReceipt(
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=global_step,
                role=role,
                rank=rank,
                world_size=world_size,
                storage_domain=storage_domain,
                stage=SaveStage.SOURCE_FROZEN,
                fg_freeze_ms=fg_freeze_ms,
                backpressure_ms=total_bp_ms,
            )
            with self._lock:
                self._receipts[attempt_id] = frozen
                self._parent_conn.send(
                    {
                        "type": "FINALIZE_EPOCH",
                        "attempt_id": attempt_id,
                        "local_path": local_path,
                        "staging_root": staging_root,
                        "run_id": run_id,
                        "global_step": global_step,
                        "role": role,
                        "rank": rank,
                        "world_size": world_size,
                        "storage_domain": storage_domain,
                        "fg_freeze_ms": fg_freeze_ms,
                        "backpressure_ms": total_bp_ms,
                        "prewritten_paths": list(prewritten_paths),
                        "json_files": list(json_files),
                    }
                )
            return frozen
        except Exception:
            with self._done_cond:
                self._in_flight_epochs.discard(attempt_id)
                self._done_cond.notify_all()
            raise

    def submit_state_dict(
        self,
        *,
        tensors: dict[str, torch.Tensor],
        save_path: str,
        staging_root: str,
        run_id: str,
        attempt_id: str,
        global_step: int,
        role: str = "actor",
        rank: int = 0,
        world_size: int = 1,
        storage_domain: str = "local",
        admission_timeout_s: Optional[float] = 60.0,
        on_complete: Optional[Callable[[], None]] = None,
    ) -> WorkerSaveReceipt:
        """Reserve bounded staging budget, pack into memfd, and hand FD to spawn writer."""
        t0 = time.monotonic_ns()
        total_bytes = max(64, estimate_tree_tensor_bytes(tensors))
        grant = self.admission.acquire(total_bytes, timeout_s=admission_timeout_s)

        fd: Optional[int] = None
        try:
            fd, packed_bytes, skeleton_bytes, _leases = _pack_tree_to_memfd(tensors)
            fg_freeze_ms = (time.monotonic_ns() - t0) / 1e6
            frozen = WorkerSaveReceipt(
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=global_step,
                role=role,
                rank=rank,
                world_size=world_size,
                storage_domain=storage_domain,
                stage=SaveStage.SOURCE_FROZEN,
                fg_freeze_ms=fg_freeze_ms,
                backpressure_ms=grant.wait_ms,
            )
            with self._lock:
                self._receipts[attempt_id] = frozen
                self._in_flight_epochs.add(attempt_id)
                self._active_grants[grant.grant_id] = grant
                self._epoch_callbacks[attempt_id] = on_complete
                self._parent_conn.send(
                    {
                        "type": "WRITE_MEMFD",
                        "total_bytes": packed_bytes,
                        "skeleton_bytes": skeleton_bytes,
                        "save_path": save_path,
                        "staging_root": staging_root,
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "grant_id": grant.grant_id,
                        "global_step": global_step,
                        "role": role,
                        "rank": rank,
                        "world_size": world_size,
                        "storage_domain": storage_domain,
                        "fg_freeze_ms": fg_freeze_ms,
                        "backpressure_ms": grant.wait_ms,
                    }
                )
                reduction.send_handle(self._parent_conn, fd, self.writer_pid)
            return frozen
        except Exception:
            with self._lock:
                self._active_grants.pop(grant.grant_id, None)
                self._in_flight_epochs.discard(attempt_id)
                self._epoch_callbacks.pop(attempt_id, None)
            self.admission.release(grant)
            raise
        finally:
            if fd is not None:
                os.close(fd)

    def poll(self, attempt_ids: list[str]) -> list[WorkerSaveReceipt]:
        with self._lock:
            return [self._receipts[aid] for aid in attempt_ids if aid in self._receipts]

    def wait(self, attempt_ids: list[str], timeout_s: float = 60.0) -> list[WorkerSaveReceipt]:
        deadline = time.monotonic() + timeout_s
        with self._done_cond:
            while True:
                done = all(
                    aid in self._receipts and self._receipts[aid].stage in (SaveStage.PERSISTED, SaveStage.FAILED)
                    for aid in attempt_ids
                )
                if done:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._done_cond.wait(timeout=min(0.1, remaining))
        return self.poll(attempt_ids)

    def close(self) -> None:
        try:
            self._parent_conn.send({"type": "SHUTDOWN"})
        except OSError:
            pass
        self._proc.join(timeout=10)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join(timeout=5)
        try:
            self._parent_conn.close()
        except OSError:
            pass
