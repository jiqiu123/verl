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
during large-model (8B–70B+) async checkpointing:
  1. NodeMemoryAdmissionController: cgroup v2 / host memory-aware admission with cold-start
     small pool, dual-watermark expansion/contraction, and strict byte budget enforcement.
  2. OffloadBorrowRegistry & ReadOnlyBorrowLease: versioned read-only borrow leases for
     CPU-offloaded FSDP tensors with a 4-sequence-point synchronization fence preventing
     in-place offload/reshard/optimizer mutation races.
  3. IsolatedSpawnWriter: dedicated ``spawn`` child process (``os.nice(19)`` + optional CPU
     affinity) receiving tensor payloads via explicit ``memfd_create`` file descriptors so
     serialization, ``fsync``, and SHA-256 hashing run completely outside the training GIL.
"""

from __future__ import annotations

import ctypes
import mmap
import multiprocessing as mp
import os
import tempfile
import threading
import time
import traceback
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
            # Under high memory pressure: contract back toward initial cold-start pool.
            self._current_pool_limit = max(self.initial_pool_bytes, self._current_pool_limit // 2)
            return
        if ratio is None or ratio <= self.low_watermark_ratio:
            # Headroom available: grow pool dynamically up to max_pool_bytes if needed.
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
                    # Once all leases hold private COW clones, detach them from live buffer tracking.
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


# ---- Isolated spawn writer subprocess using explicit memfd_create FDs ----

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


def _pack_tensors_to_memfd(
    tensors: dict[str, torch.Tensor],
) -> tuple[int, int, list[dict[str, Any]]]:
    """Pack contiguous CPU tensors into a single anonymous shared-memory FD."""
    layout: list[dict[str, Any]] = []
    offset = 0
    ordered_views: list[tuple[torch.Tensor, int]] = []
    for key, t in tensors.items():
        cpu_t = t.detach().contiguous()
        if cpu_t.is_cuda:
            cpu_t = cpu_t.cpu()
        nbytes = cpu_t.numel() * cpu_t.element_size()
        layout.append(
            {
                "key": key,
                "dtype": _dtype_to_name(cpu_t.dtype),
                "shape": list(cpu_t.shape),
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        ordered_views.append((cpu_t, nbytes))
        offset += nbytes

    total_bytes = max(1, offset)
    fd = _create_anon_shm_fd(f"verl_ckpt_stage_{os.getpid()}")
    os.ftruncate(fd, total_bytes)
    mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
    try:
        cursor = 0
        for cpu_t, nbytes in ordered_views:
            if nbytes > 0:
                raw_bytes = cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes()
                mm[cursor : cursor + nbytes] = raw_bytes
                cursor += nbytes
    finally:
        mm.close()
    return fd, total_bytes, layout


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

    while True:
        msg = cmd_conn.recv()
        if msg is None or msg.get("type") == "SHUTDOWN":
            break
        if msg.get("type") != "WRITE_MEMFD":
            continue

        fd = reduction.recv_handle(cmd_conn)
        total_bytes = msg["total_bytes"]
        layout = msg["layout"]
        save_path = msg["save_path"]
        staging_root = msg["staging_root"]
        run_id = msg["run_id"]
        attempt_id = msg["attempt_id"]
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

            mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_READ)
            try:
                reconstructed: dict[str, torch.Tensor] = {}
                for item in layout:
                    dt = _DTYPE_BY_NAME[item["dtype"]]
                    off = item["offset"]
                    nb = item["nbytes"]
                    if nb == 0:
                        reconstructed[item["key"]] = torch.empty(item["shape"], dtype=dt)
                    else:
                        buf = bytearray(mm[off : off + nb])
                        t = torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(item["shape"]).clone()
                        reconstructed[item["key"]] = t
            finally:
                mm.close()

            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(reconstructed, save_path)
            fsync_file(save_path)
            fsync_dir(os.path.dirname(save_path))
            art: FileArtifactEntry = compute_file_artifact(save_path, staging_root)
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
            cmd_conn.send({"type": "RESULT", "receipt": rec.to_dict(), "writer_pid": os.getpid()})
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
            cmd_conn.send({"type": "RESULT", "receipt": rec.to_dict(), "writer_pid": os.getpid()})
        finally:
            os.close(fd)


class IsolatedSpawnWriter:
    """Manages an isolated ``spawn`` writer child process fed via bounded ``memfd_create`` buffers."""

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
        self._in_flight: dict[str, tuple[AdmissionGrant, Optional[Callable[[], None]]]] = {}
        self._receipts: dict[str, WorkerSaveReceipt] = {}
        self._reader_thread = threading.Thread(target=self._result_reader, daemon=True)
        self._reader_thread.start()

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
            if msg.get("type") == "RESULT":
                rec = WorkerSaveReceipt.from_dict(msg["receipt"])
                with self._lock:
                    self._receipts[rec.attempt_id] = rec
                    entry = self._in_flight.pop(rec.attempt_id, None)
                if entry is not None:
                    grant, on_complete = entry
                    if on_complete is not None:
                        on_complete()
                    self.admission.release(grant)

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
        """Reserve bounded staging budget, pack into memfd_create, and hand FD to spawn writer."""
        t0 = time.monotonic_ns()
        total_bytes = max(1, sum(t.numel() * t.element_size() for t in tensors.values()))
        grant = self.admission.acquire(total_bytes, timeout_s=admission_timeout_s)

        fd: Optional[int] = None
        try:
            fd, packed_bytes, layout = _pack_tensors_to_memfd(tensors)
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
                self._in_flight[attempt_id] = (grant, on_complete)
                self._parent_conn.send(
                    {
                        "type": "WRITE_MEMFD",
                        "total_bytes": packed_bytes,
                        "layout": layout,
                        "save_path": save_path,
                        "staging_root": staging_root,
                        "run_id": run_id,
                        "attempt_id": attempt_id,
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
        while time.monotonic() < deadline:
            with self._lock:
                done = all(
                    aid in self._receipts and self._receipts[aid].stage in (SaveStage.PERSISTED, SaveStage.FAILED)
                    for aid in attempt_ids
                )
            if done:
                break
            time.sleep(0.01)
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
