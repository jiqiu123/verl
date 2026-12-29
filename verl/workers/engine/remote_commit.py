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

"""Remote atomic checkpoint commit & SHA-256 verified restore adapters (S3 / OSS / HDFS / Shared POSIX).

Implements the engineering spec's remote storage domain invariants:
  1. Never uploads from local ``.staging/``; only locally ``COMMITTED`` steps with a valid
     ``COMMIT.json`` are eligible for remote publication.
  2. Two atomic remote commit protocols matching backend capabilities:
     - Rename-capable backends (Shared POSIX / NFS / Lustre / GPFS / HDFS): upload into
       ``.staging/<attempt_id>/`` -> write remote ``COMMIT.json`` -> atomic directory rename
       to ``global_step_<N>`` (refusing overwrite if another ``attempt_id`` already committed).
     - Object-store backends without atomic directory rename (S3 / OSS): upload artifacts to
       immutable prefix ``attempts/<attempt_id>/`` -> publish single exclusive commit pointer
       ``commits/global_step_<N>.COMMIT.json`` using conditional create (S3 ``If-None-Match: *`` /
       OSS ``x-oss-forbid-overwrite: true`` / POSIX ``O_EXCL``), ensuring late writers can never
       contaminate a committed epoch.
  3. Strict numeric frontier discovery (``int(step)``, handling ``9`` vs ``10``) without trusting
     stale ``latest_remote_checkpoint.json`` pointers.
  4. Verified remote restore: downloads into local ``.restore_staging/<attempt_id>/``, re-verifies
     every artifact's byte size and SHA-256 against remote ``COMMIT.json``, automatically falls
     back to the next highest intact committed step on corruption, then atomically renames into
     ``<local_root>/global_step_<N>``.
  5. Strict fault-domain isolation & GC pin protection: ``AsyncRemoteUploader`` pins each locally
     committed step via ``CheckpointCoordinator.pin_for_remote_upload(step)`` BEFORE local GC runs;
     remote upload failure never revokes ``local_frontier`` and safely unpins the local step.
"""

from __future__ import annotations

import abc
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from verl.workers.engine.checkpoint_lifecycle import (
    COMMIT_FILENAME,
    PROTOCOL_VERSION,
    TRACKER_FILENAME,
    AsyncCheckpointError,
    CheckpointCoordinator,
    atomic_write_text,
    fsync_dir,
    fsync_file,
    fsync_tree,
    read_commit_manifest,
)

logger = logging.getLogger(__name__)

REMOTE_LATEST_FILENAME = "latest_remote_checkpoint.json"
_STEP_DIR_RE = re.compile(r"^global_step_(\d+)$")
_OBJ_COMMIT_RE = re.compile(r"^global_step_(\d+)\.COMMIT\.json$")


class RemoteCommitConflictError(RuntimeError):
    """Raised when a remote attempt tries to overwrite a step committed by a different attempt_id."""


class RemoteRestoreError(RuntimeError):
    """Raised when no intact remote checkpoint can be verified and restored."""


def _sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            total += len(buf)
            h.update(buf)
    return total, h.hexdigest()


@dataclass(frozen=True)
class RemoteCheckpointInfo:
    """Metadata describing a committed checkpoint discovered in a remote domain."""

    global_step: int
    attempt_id: str
    run_id: str
    artifact_kind: str
    remote_layout: str  # "dir_rename" | "object_commit_pointer"
    base_prefix: str  # e.g. "global_step_10" or "attempts/step_10_abc123"
    manifest: dict[str, Any]


@dataclass(frozen=True)
class RemoteUploadResult:
    """Outcome of a single remote upload attempt."""

    global_step: int
    attempt_id: str
    success: bool
    remote_layout: str
    uploaded_files: int = 0
    uploaded_bytes: int = 0
    duration_s: float = 0.0
    error_type: Optional[str] = None
    error_message: Optional[str] = None


class RemoteStorageBackend(abc.ABC):
    """Abstract remote storage interface separating rename-capable FS from object stores."""

    supports_atomic_dir_rename: bool = False
    scheme: str = "posix"

    @abc.abstractmethod
    def put_file(self, local_path: str, remote_relpath: str) -> None:
        """Upload a local file to ``remote_relpath`` under the remote root."""

    @abc.abstractmethod
    def put_bytes(self, data: bytes, remote_relpath: str, *, overwrite: bool = True) -> None:
        """Write raw bytes to ``remote_relpath``. Raises ``FileExistsError`` when ``overwrite=False`` and present."""

    @abc.abstractmethod
    def get_file(self, remote_relpath: str, local_path: str) -> None:
        """Download ``remote_relpath`` to ``local_path``."""

    @abc.abstractmethod
    def get_bytes(self, remote_relpath: str) -> Optional[bytes]:
        """Read ``remote_relpath`` bytes, or return ``None`` if absent."""

    @abc.abstractmethod
    def exists(self, remote_relpath: str) -> bool:
        """Return True if a file or directory prefix exists at ``remote_relpath``."""

    @abc.abstractmethod
    def list_children(self, remote_relpath: str = "") -> list[str]:
        """List immediate child names (files or subdirectories) under ``remote_relpath``."""

    @abc.abstractmethod
    def delete_prefix(self, remote_relpath: str) -> None:
        """Recursively delete a file or directory/key prefix (best-effort idempotent)."""

    def rename_dir_atomic(self, src_relpath: str, dst_relpath: str) -> None:
        """Atomically publish ``src_relpath`` -> ``dst_relpath`` (only for rename-capable backends)."""
        raise NotImplementedError(f"{type(self).__name__} does not support atomic directory rename")


class PosixMirrorRemoteBackend(RemoteStorageBackend):
    """Shared POSIX / NFS / Lustre / GPFS remote backend with atomic sibling rename & O_EXCL writes."""

    supports_atomic_dir_rename: bool = True
    scheme: str = "file"

    def __init__(self, root_dir: str):
        self.root_dir = os.path.abspath(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)

    def _abs(self, relpath: str) -> str:
        rel = relpath.strip("/")
        return os.path.join(self.root_dir, rel) if rel else self.root_dir

    def put_file(self, local_path: str, remote_relpath: str) -> None:
        dst = self._abs(remote_relpath)
        parent = os.path.dirname(dst)
        os.makedirs(parent, exist_ok=True)
        tmp = os.path.join(parent, f".{os.path.basename(dst)}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            shutil.copyfile(local_path, tmp)
            fsync_file(tmp)
            os.replace(tmp, dst)
            fsync_dir(parent)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise

    def put_bytes(self, data: bytes, remote_relpath: str, *, overwrite: bool = True) -> None:
        dst = self._abs(remote_relpath)
        parent = os.path.dirname(dst)
        os.makedirs(parent, exist_ok=True)
        if not overwrite:
            fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(fd, data)
                os.fsync(fd)
            finally:
                os.close(fd)
            fsync_dir(parent)
            return
        tmp = os.path.join(parent, f".{os.path.basename(dst)}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                os.write(fd, data)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, dst)
            fsync_dir(parent)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise

    def get_file(self, remote_relpath: str, local_path: str) -> None:
        src = self._abs(remote_relpath)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Remote artifact missing: {src}")
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        shutil.copyfile(src, local_path)

    def get_bytes(self, remote_relpath: str) -> Optional[bytes]:
        src = self._abs(remote_relpath)
        if not os.path.isfile(src):
            return None
        with open(src, "rb") as f:
            return f.read()

    def exists(self, remote_relpath: str) -> bool:
        return os.path.exists(self._abs(remote_relpath))

    def list_children(self, remote_relpath: str = "") -> list[str]:
        target = self._abs(remote_relpath)
        if not os.path.isdir(target):
            return []
        return sorted(os.listdir(target))

    def delete_prefix(self, remote_relpath: str) -> None:
        target = self._abs(remote_relpath)
        if os.path.isdir(target):
            shutil.rmtree(target, ignore_errors=True)
        elif os.path.isfile(target):
            try:
                os.unlink(target)
            except OSError:
                pass

    def rename_dir_atomic(self, src_relpath: str, dst_relpath: str) -> None:
        src = self._abs(src_relpath)
        dst = self._abs(dst_relpath)
        fsync_tree(src)
        if os.path.exists(dst):
            raise FileExistsError(f"Destination already exists: {dst}")
        os.rename(src, dst)
        fsync_dir(os.path.dirname(dst))


class LocalObjectStoreBackend(PosixMirrorRemoteBackend):
    """Disk-backed S3/OSS object-store emulator (``supports_atomic_dir_rename=False``, real ``O_EXCL`` commits)."""

    supports_atomic_dir_rename: bool = False
    scheme: str = "objstore"

    def rename_dir_atomic(self, src_relpath: str, dst_relpath: str) -> None:
        raise NotImplementedError("Object stores do not support atomic directory rename")


class HdfsCliRemoteBackend(RemoteStorageBackend):
    """HDFS backend via ``hdfs dfs`` CLI with strict exit-code checks and atomic NameNode ``-mv``."""

    supports_atomic_dir_rename: bool = True
    scheme: str = "hdfs"

    def __init__(self, root_uri: str, hdfs_bin: Optional[str] = None, timeout_s: float = 300.0):
        self.root_uri = root_uri.rstrip("/")
        self.hdfs_bin = hdfs_bin or shutil.which("hdfs") or "hdfs"
        self.timeout_s = float(timeout_s)

    def _uri(self, relpath: str) -> str:
        rel = relpath.strip("/")
        return f"{self.root_uri}/{rel}" if rel else self.root_uri

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
        proc = subprocess.run(
            [self.hdfs_bin, "dfs", *args],
            capture_output=True,
            timeout=self.timeout_s,
            check=False,
        )
        if check and proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise OSError(f"hdfs dfs {' '.join(args)} failed (rc={proc.returncode}): {stderr}")
        return proc

    def put_file(self, local_path: str, remote_relpath: str) -> None:
        dst = self._uri(remote_relpath)
        parent = dst.rsplit("/", 1)[0]
        self._run("-mkdir", "-p", parent)
        self._run("-put", "-f", local_path, dst)

    def put_bytes(self, data: bytes, remote_relpath: str, *, overwrite: bool = True) -> None:
        dst = self._uri(remote_relpath)
        if not overwrite and self.exists(remote_relpath):
            raise FileExistsError(f"HDFS object already exists: {dst}")
        parent = dst.rsplit("/", 1)[0]
        self._run("-mkdir", "-p", parent)
        tmp = os.path.join("/tmp", f".verl_hdfs_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            if overwrite:
                self._run("-put", "-f", tmp, dst)
            else:
                proc = self._run("-put", tmp, dst, check=False)
                if proc.returncode != 0:
                    if self.exists(remote_relpath):
                        raise FileExistsError(f"HDFS exclusive put conflict: {dst}")
                    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise OSError(f"hdfs dfs -put failed (rc={proc.returncode}): {stderr}")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def get_file(self, remote_relpath: str, local_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        if os.path.exists(local_path):
            os.unlink(local_path)
        self._run("-get", self._uri(remote_relpath), local_path)

    def get_bytes(self, remote_relpath: str) -> Optional[bytes]:
        proc = self._run("-cat", self._uri(remote_relpath), check=False)
        if proc.returncode != 0:
            return None
        return proc.stdout

    def exists(self, remote_relpath: str) -> bool:
        return self._run("-test", "-e", self._uri(remote_relpath), check=False).returncode == 0

    def list_children(self, remote_relpath: str = "") -> list[str]:
        proc = self._run("-ls", "-C", self._uri(remote_relpath), check=False)
        if proc.returncode != 0:
            return []
        names: list[str] = []
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            item = line.strip().rstrip("/")
            if not item:
                continue
            names.append(item.rsplit("/", 1)[-1])
        return sorted(set(names))

    def delete_prefix(self, remote_relpath: str) -> None:
        self._run("-rm", "-r", "-f", "-skipTrash", self._uri(remote_relpath), check=False)

    def rename_dir_atomic(self, src_relpath: str, dst_relpath: str) -> None:
        if self.exists(dst_relpath):
            raise FileExistsError(f"HDFS destination already exists: {self._uri(dst_relpath)}")
        self._run("-mv", self._uri(src_relpath), self._uri(dst_relpath))


class S3ObjectRemoteBackend(RemoteStorageBackend):
    """Amazon S3 / S3-compatible object store backend using conditional ``IfNoneMatch='*'`` commit pointers."""

    supports_atomic_dir_rename: bool = False
    scheme: str = "s3"

    def __init__(self, root_uri: str, client: Any = None):
        parsed = urlparse(root_uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError(f"Invalid S3 URI: {root_uri}")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        if client is None:
            try:
                import boto3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError("S3ObjectRemoteBackend requires boto3 installed") from exc
            client = boto3.client("s3")
        self._client = client

    def _key(self, relpath: str) -> str:
        rel = relpath.strip("/")
        if self.prefix and rel:
            return f"{self.prefix}/{rel}"
        return self.prefix or rel

    def put_file(self, local_path: str, remote_relpath: str) -> None:
        self._client.upload_file(local_path, self.bucket, self._key(remote_relpath))

    def put_bytes(self, data: bytes, remote_relpath: str, *, overwrite: bool = True) -> None:
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": self._key(remote_relpath), "Body": data}
        if not overwrite:
            kwargs["IfNoneMatch"] = "*"
        try:
            self._client.put_object(**kwargs)
        except Exception as exc:
            code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if not overwrite and code in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
                key_path = self._key(remote_relpath)
                raise FileExistsError(f"S3 exclusive put conflict: s3://{self.bucket}/{key_path}") from exc
            raise

    def get_file(self, remote_relpath: str, local_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        self._client.download_file(self.bucket, self._key(remote_relpath), local_path)

    def get_bytes(self, remote_relpath: str) -> Optional[bytes]:
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=self._key(remote_relpath))
            return resp["Body"].read()
        except Exception as exc:
            code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if code in ("NoSuchKey", "404", "NotFound"):
                return None
            raise

    def exists(self, remote_relpath: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=self._key(remote_relpath))
            return True
        except Exception:
            return False

    def list_children(self, remote_relpath: str = "") -> list[str]:
        base = self._key(remote_relpath)
        prefix = f"{base}/" if base else ""
        names: set[str] = set()
        token: Optional[str] = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix, "Delimiter": "/"}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self._client.list_objects_v2(**kwargs)
            for item in resp.get("Contents", []):
                key = item["Key"]
                if key.startswith(prefix):
                    tail = key[len(prefix) :].strip("/")
                    if tail:
                        names.add(tail.split("/", 1)[0])
            for cp in resp.get("CommonPrefixes", []):
                p = cp["Prefix"]
                if p.startswith(prefix):
                    tail = p[len(prefix) :].strip("/")
                    if tail:
                        names.add(tail)
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
        return sorted(names)

    def delete_prefix(self, remote_relpath: str) -> None:
        base = self._key(remote_relpath)
        prefix = base
        token: Optional[str] = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self._client.list_objects_v2(**kwargs)
            keys = [
                {"Key": item["Key"]}
                for item in resp.get("Contents", [])
                if not base or item["Key"] == base or item["Key"].startswith(f"{base}/")
            ]
            if keys:
                self._client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")


class OssObjectRemoteBackend(RemoteStorageBackend):
    """Alibaba Cloud OSS backend using ``x-oss-forbid-overwrite: true`` exclusive commit pointers."""

    supports_atomic_dir_rename: bool = False
    scheme: str = "oss"

    def __init__(self, root_uri: str, bucket_client: Any = None):
        parsed = urlparse(root_uri)
        if parsed.scheme != "oss" or not parsed.netloc:
            raise ValueError(f"Invalid OSS URI: {root_uri}")
        self.bucket_name = parsed.netloc
        self.prefix = parsed.path.strip("/")
        if bucket_client is None:
            try:
                import oss2  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError("OssObjectRemoteBackend requires oss2 installed") from exc
            endpoint = os.environ.get("OSS_ENDPOINT", "")
            ak = os.environ.get("OSS_ACCESS_KEY_ID", "")
            sk = os.environ.get("OSS_ACCESS_KEY_SECRET", "")
            if not (endpoint and ak and sk):
                raise ValueError(
                    "OSS_ENDPOINT, OSS_ACCESS_KEY_ID, and OSS_ACCESS_KEY_SECRET must be set for OssObjectRemoteBackend"
                )
            bucket_client = oss2.Bucket(oss2.Auth(ak, sk), endpoint, self.bucket_name)
        self._bucket = bucket_client

    def _key(self, relpath: str) -> str:
        rel = relpath.strip("/")
        if self.prefix and rel:
            return f"{self.prefix}/{rel}"
        return self.prefix or rel

    def put_file(self, local_path: str, remote_relpath: str) -> None:
        self._bucket.put_object_from_file(self._key(remote_relpath), local_path)

    def put_bytes(self, data: bytes, remote_relpath: str, *, overwrite: bool = True) -> None:
        headers = {"x-oss-forbid-overwrite": "true"} if not overwrite else None
        try:
            self._bucket.put_object(self._key(remote_relpath), data, headers=headers)
        except Exception as exc:
            code = str(getattr(exc, "code", ""))
            status = getattr(exc, "status", None)
            if not overwrite and (code == "FileAlreadyExists" or status == 409):
                raise FileExistsError(
                    f"OSS exclusive put conflict: oss://{self.bucket_name}/{self._key(remote_relpath)}"
                ) from exc
            raise

    def get_file(self, remote_relpath: str, local_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        self._bucket.get_object_to_file(self._key(remote_relpath), local_path)

    def get_bytes(self, remote_relpath: str) -> Optional[bytes]:
        try:
            return self._bucket.get_object(self._key(remote_relpath)).read()
        except Exception as exc:
            if getattr(exc, "status", None) == 404 or str(getattr(exc, "code", "")) == "NoSuchKey":
                return None
            raise

    def exists(self, remote_relpath: str) -> bool:
        return bool(self._bucket.object_exists(self._key(remote_relpath)))

    def list_children(self, remote_relpath: str = "") -> list[str]:
        base = self._key(remote_relpath)
        prefix = f"{base}/" if base else ""
        names: set[str] = set()
        marker = ""
        while True:
            res = self._bucket.list_objects(prefix=prefix, delimiter="/", marker=marker)
            for obj in getattr(res, "object_list", []):
                if obj.key.startswith(prefix):
                    tail = obj.key[len(prefix) :].strip("/")
                    if tail:
                        names.add(tail.split("/", 1)[0])
            for p in getattr(res, "prefix_list", []):
                if p.startswith(prefix):
                    tail = p[len(prefix) :].strip("/")
                    if tail:
                        names.add(tail)
            if not getattr(res, "is_truncated", False):
                break
            marker = getattr(res, "next_marker", "")
        return sorted(names)

    def delete_prefix(self, remote_relpath: str) -> None:
        base = self._key(remote_relpath)
        prefix = base
        marker = ""
        while True:
            res = self._bucket.list_objects(prefix=prefix, marker=marker)
            keys = [
                obj.key
                for obj in getattr(res, "object_list", [])
                if not base or obj.key == base or obj.key.startswith(f"{base}/")
            ]
            if keys:
                self._bucket.batch_delete_objects(keys)
            if not getattr(res, "is_truncated", False):
                break
            marker = getattr(res, "next_marker", "")


def create_remote_backend(uri: str, **kwargs: Any) -> RemoteStorageBackend:
    """Instantiate the appropriate ``RemoteStorageBackend`` from a URI or POSIX path."""
    if uri.startswith("s3://"):
        return S3ObjectRemoteBackend(uri, **kwargs)
    if uri.startswith("oss://"):
        return OssObjectRemoteBackend(uri, **kwargs)
    if uri.startswith("hdfs://"):
        return HdfsCliRemoteBackend(uri, **kwargs)
    if uri.startswith("objstore://"):
        return LocalObjectStoreBackend(uri[len("objstore://") :])
    if uri.startswith("file://"):
        return PosixMirrorRemoteBackend(uri[len("file://") :])
    return PosixMirrorRemoteBackend(uri)


class RemoteAtomicCommitAdapter:
    """Atomic remote checkpoint publisher & SHA-256 verified restorer across POSIX/HDFS/S3/OSS."""

    def __init__(
        self,
        backend: RemoteStorageBackend,
        *,
        max_remote_ckpt_to_keep: Optional[int] = None,
        upload_hook: Optional[Callable[[int, str], None]] = None,
    ):
        self.backend = backend
        self.max_remote_ckpt_to_keep = max_remote_ckpt_to_keep
        self.upload_hook = upload_hook

    def _build_remote_manifest(
        self, local_manifest: dict[str, Any], *, attempt_prefix: Optional[str]
    ) -> dict[str, Any]:
        manifest = dict(local_manifest)
        manifest["protocol_version"] = PROTOCOL_VERSION
        manifest["storage_domain"] = "remote"
        manifest["remote_committed_ts_ns"] = time.time_ns()
        if self.backend.supports_atomic_dir_rename:
            manifest["remote_layout"] = "dir_rename"
        else:
            manifest["remote_layout"] = "object_commit_pointer"
            manifest["attempt_prefix"] = attempt_prefix
        return manifest

    def _update_remote_latest_best_effort(self, step: int, attempt_id: str) -> None:
        try:
            current_raw = self.backend.get_bytes(REMOTE_LATEST_FILENAME)
            if current_raw is not None:
                cur = json.loads(current_raw.decode("utf-8"))
                if int(cur.get("global_step", -1)) >= step:
                    return
            payload = json.dumps(
                {
                    "global_step": step,
                    "attempt_id": attempt_id,
                    "updated_ts_ns": time.time_ns(),
                },
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
            self.backend.put_bytes(payload, REMOTE_LATEST_FILENAME, overwrite=True)
        except Exception as exc:  # best-effort index only
            logger.warning("Best-effort update of %s failed (commit remains valid): %s", REMOTE_LATEST_FILENAME, exc)

    def upload_committed_step(self, local_step_dir: str) -> RemoteUploadResult:
        """Atomically publish a locally COMMITTED ``global_step_<N>`` directory to the remote domain."""
        t0 = time.monotonic()
        local_manifest = read_commit_manifest(local_step_dir)
        if local_manifest is None:
            raise ValueError(f"Refusing remote upload: {local_step_dir} has no valid local {COMMIT_FILENAME}")

        step = int(local_manifest["global_step"])
        attempt_id = str(local_manifest["attempt_id"])
        artifacts = list(local_manifest.get("artifacts", []))
        remote_layout = "dir_rename" if self.backend.supports_atomic_dir_rename else "object_commit_pointer"

        if self.backend.supports_atomic_dir_rename:
            staging_prefix = f".staging/{attempt_id}"
            target_prefix = f"global_step_{step}"
        else:
            staging_prefix = f"attempts/{attempt_id}"
            target_prefix = f"commits/global_step_{step}.{COMMIT_FILENAME}"

        uploaded_files = 0
        uploaded_bytes = 0
        try:
            for art in artifacts:
                relpath = str(art["relpath"])
                local_file = os.path.join(local_step_dir, relpath)
                if not os.path.isfile(local_file):
                    raise FileNotFoundError(f"Local committed artifact missing before remote upload: {local_file}")
                actual_size, actual_sha = _sha256_file(local_file)
                if actual_size != int(art["size_bytes"]) or actual_sha != str(art["checksum_hex"]):
                    raise ValueError(
                        f"Local artifact integrity mismatch before upload for {relpath}: "
                        f"expected ({art['size_bytes']}, {art['checksum_hex']}), got ({actual_size}, {actual_sha})"
                    )
                if self.upload_hook is not None:
                    self.upload_hook(step, relpath)
                self.backend.put_file(local_file, f"{staging_prefix}/{relpath}")
                uploaded_files += 1
                uploaded_bytes += actual_size

            remote_manifest = self._build_remote_manifest(
                local_manifest,
                attempt_prefix=None if self.backend.supports_atomic_dir_rename else staging_prefix,
            )
            manifest_bytes = json.dumps(remote_manifest, indent=2, sort_keys=True).encode("utf-8")
            self.backend.put_bytes(manifest_bytes, f"{staging_prefix}/{COMMIT_FILENAME}", overwrite=True)

            if self.backend.supports_atomic_dir_rename:
                existing_raw = self.backend.get_bytes(f"{target_prefix}/{COMMIT_FILENAME}")
                if existing_raw is not None:
                    existing = json.loads(existing_raw.decode("utf-8"))
                    if existing.get("attempt_id") == attempt_id:
                        self.backend.delete_prefix(staging_prefix)
                    else:
                        self.backend.delete_prefix(staging_prefix)
                        raise RemoteCommitConflictError(
                            f"Refusing to overwrite remote {target_prefix} "
                            f"(existing attempt={existing.get('attempt_id')}, incoming attempt={attempt_id})"
                        )
                else:
                    try:
                        self.backend.rename_dir_atomic(staging_prefix, target_prefix)
                    except FileExistsError:
                        existing_raw2 = self.backend.get_bytes(f"{target_prefix}/{COMMIT_FILENAME}")
                        existing2 = json.loads(existing_raw2.decode("utf-8")) if existing_raw2 else {}
                        self.backend.delete_prefix(staging_prefix)
                        if existing2.get("attempt_id") != attempt_id:
                            raise RemoteCommitConflictError(
                                f"Concurrent remote commit conflict at {target_prefix}: "
                                f"existing={existing2.get('attempt_id')}, incoming={attempt_id}"
                            ) from None
            else:
                try:
                    self.backend.put_bytes(manifest_bytes, target_prefix, overwrite=False)
                except FileExistsError:
                    existing_raw = self.backend.get_bytes(target_prefix)
                    existing = json.loads(existing_raw.decode("utf-8")) if existing_raw else {}
                    if existing.get("attempt_id") != attempt_id:
                        self.backend.delete_prefix(staging_prefix)
                        raise RemoteCommitConflictError(
                            f"Refusing to overwrite object-store commit pointer {target_prefix} "
                            f"(existing attempt={existing.get('attempt_id')}, incoming attempt={attempt_id})"
                        ) from None

            self._update_remote_latest_best_effort(step, attempt_id)
            if self.max_remote_ckpt_to_keep and self.max_remote_ckpt_to_keep > 0:
                self.prune_remote_checkpoints(self.max_remote_ckpt_to_keep, protected_steps={step})

            return RemoteUploadResult(
                global_step=step,
                attempt_id=attempt_id,
                success=True,
                remote_layout=remote_layout,
                uploaded_files=uploaded_files,
                uploaded_bytes=uploaded_bytes,
                duration_s=round(time.monotonic() - t0, 4),
            )
        except Exception:
            if self.backend.supports_atomic_dir_rename:
                self.backend.delete_prefix(staging_prefix)
            raise

    def discover_remote_checkpoints(
        self, *, required_artifact_kind: Optional[str] = None
    ) -> list[RemoteCheckpointInfo]:
        """Discover all committed remote checkpoints sorted by numeric ``int(step)`` descending."""
        discovered: list[RemoteCheckpointInfo] = []

        if self.backend.supports_atomic_dir_rename:
            for name in self.backend.list_children(""):
                m = _STEP_DIR_RE.match(name)
                if not m:
                    continue
                dir_step = int(m.group(1))
                raw = self.backend.get_bytes(f"{name}/{COMMIT_FILENAME}")
                if raw is None:
                    continue
                try:
                    manifest = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    continue
                if int(manifest.get("global_step", -1)) != dir_step:
                    continue
                kind = str(manifest.get("artifact_kind", "resumable_train"))
                if required_artifact_kind is not None and kind != required_artifact_kind:
                    continue
                discovered.append(
                    RemoteCheckpointInfo(
                        global_step=dir_step,
                        attempt_id=str(manifest.get("attempt_id", "")),
                        run_id=str(manifest.get("run_id", "")),
                        artifact_kind=kind,
                        remote_layout="dir_rename",
                        base_prefix=name,
                        manifest=manifest,
                    )
                )
        else:
            for name in self.backend.list_children("commits"):
                m = _OBJ_COMMIT_RE.match(name)
                if not m:
                    continue
                ptr_step = int(m.group(1))
                raw = self.backend.get_bytes(f"commits/{name}")
                if raw is None:
                    continue
                try:
                    manifest = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    continue
                if int(manifest.get("global_step", -1)) != ptr_step:
                    continue
                attempt_prefix = str(manifest.get("attempt_prefix", ""))
                if not attempt_prefix:
                    continue
                kind = str(manifest.get("artifact_kind", "resumable_train"))
                if required_artifact_kind is not None and kind != required_artifact_kind:
                    continue
                discovered.append(
                    RemoteCheckpointInfo(
                        global_step=ptr_step,
                        attempt_id=str(manifest.get("attempt_id", "")),
                        run_id=str(manifest.get("run_id", "")),
                        artifact_kind=kind,
                        remote_layout="object_commit_pointer",
                        base_prefix=attempt_prefix,
                        manifest=manifest,
                    )
                )

        discovered.sort(key=lambda info: info.global_step, reverse=True)
        return discovered

    def restore_latest_remote_checkpoint(
        self,
        local_root: str,
        *,
        required_artifact_kind: Optional[str] = None,
    ) -> tuple[str, RemoteCheckpointInfo]:
        """Download, SHA-256 verify, and atomically publish the highest intact remote checkpoint locally.

        If the highest remote checkpoint has any missing/corrupted artifact, discards staging and
        automatically falls back to the next highest intact committed step.
        """
        local_root = os.path.abspath(local_root)
        os.makedirs(local_root, exist_ok=True)
        restore_staging_root = os.path.join(local_root, ".restore_staging")
        os.makedirs(restore_staging_root, exist_ok=True)

        candidates = self.discover_remote_checkpoints(required_artifact_kind=required_artifact_kind)
        if not candidates:
            raise RemoteRestoreError("No committed remote checkpoints found")

        failures: list[str] = []
        for info in candidates:
            target_dir = os.path.join(local_root, f"global_step_{info.global_step}")
            # Fast idempotent check: if local target already exists with same attempt_id and passes SHA-256
            existing_local = read_commit_manifest(target_dir)
            if existing_local is not None and existing_local.get("attempt_id") == info.attempt_id:
                if self._verify_local_tree_integrity(target_dir, info.manifest):
                    atomic_write_text(os.path.join(local_root, TRACKER_FILENAME), str(info.global_step))
                    return target_dir, info

            staging_dir = os.path.join(restore_staging_root, f"step_{info.global_step}_{uuid.uuid4().hex[:8]}")
            os.makedirs(staging_dir, exist_ok=True)
            try:
                artifacts = list(info.manifest.get("artifacts", []))
                for art in artifacts:
                    relpath = str(art["relpath"])
                    expected_size = int(art["size_bytes"])
                    expected_sha = str(art["checksum_hex"])
                    dst_file = os.path.join(staging_dir, relpath)
                    self.backend.get_file(f"{info.base_prefix}/{relpath}", dst_file)
                    actual_size, actual_sha = _sha256_file(dst_file)
                    if actual_size != expected_size or actual_sha != expected_sha:
                        raise ValueError(
                            f"SHA-256 verification failed for step {info.global_step} artifact {relpath}: "
                            f"expected ({expected_size}, {expected_sha}), got ({actual_size}, {actual_sha})"
                        )

                local_manifest = dict(info.manifest)
                local_manifest["restored_from_remote"] = True
                atomic_write_text(
                    os.path.join(staging_dir, COMMIT_FILENAME),
                    json.dumps(local_manifest, indent=2, sort_keys=True),
                )
                fsync_tree(staging_dir)

                if os.path.exists(target_dir):
                    trash_root = os.path.join(local_root, ".trash")
                    os.makedirs(trash_root, exist_ok=True)
                    trash_dst = os.path.join(trash_root, f"replaced_step_{info.global_step}_{uuid.uuid4().hex[:8]}")
                    os.rename(target_dir, trash_dst)
                    shutil.rmtree(trash_dst, ignore_errors=True)

                os.rename(staging_dir, target_dir)
                fsync_dir(local_root)
                atomic_write_text(os.path.join(local_root, TRACKER_FILENAME), str(info.global_step))
                return target_dir, info
            except Exception as exc:
                logger.warning(
                    "Remote checkpoint step %d (attempt=%s) failed integrity verification; falling back: %s",
                    info.global_step,
                    info.attempt_id,
                    exc,
                )
                failures.append(f"step {info.global_step}: {exc}")
                shutil.rmtree(staging_dir, ignore_errors=True)

        raise RemoteRestoreError(f"All remote checkpoints failed integrity verification: {'; '.join(failures)}")

    @staticmethod
    def _verify_local_tree_integrity(step_dir: str, manifest: dict[str, Any]) -> bool:
        for art in manifest.get("artifacts", []):
            fpath = os.path.join(step_dir, str(art["relpath"]))
            if not os.path.isfile(fpath):
                return False
            sz, sha = _sha256_file(fpath)
            if sz != int(art["size_bytes"]) or sha != str(art["checksum_hex"]):
                return False
        return True

    def prune_remote_checkpoints(self, max_keep: int, *, protected_steps: Optional[set[int]] = None) -> list[int]:
        """Retire excess old remote checkpoints after a newer frontier is committed."""
        if max_keep <= 0:
            return []
        protected = set(protected_steps or ())
        discovered = self.discover_remote_checkpoints()
        if len(discovered) <= max_keep:
            return []
        retired: list[int] = []
        for info in discovered[max_keep:]:
            if info.global_step in protected:
                continue
            if info.remote_layout == "dir_rename":
                self.backend.delete_prefix(info.base_prefix)
            else:
                self.backend.delete_prefix(f"commits/global_step_{info.global_step}.{COMMIT_FILENAME}")
                self.backend.delete_prefix(info.base_prefix)
            retired.append(info.global_step)
        return retired


class AsyncRemoteUploader:
    """Background remote uploader integrated with ``CheckpointCoordinator`` GC pinning & fault isolation."""

    def __init__(
        self,
        coordinator: CheckpointCoordinator,
        adapter: RemoteAtomicCommitAdapter,
        *,
        remote_error_policy: str = "log_and_keep_local",
    ):
        if remote_error_policy not in ("log_and_keep_local", "fail_fast"):
            raise ValueError(f"Invalid remote_error_policy: {remote_error_policy}")
        self.coordinator = coordinator
        self.adapter = adapter
        self.remote_error_policy = remote_error_policy
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verl-remote-upload")
        self._lock = threading.Lock()
        self._futures: dict[int, Future[RemoteUploadResult]] = {}
        self._results: dict[int, RemoteUploadResult] = {}
        self._unacked_errors: list[AsyncCheckpointError] = []

    def on_local_commit(self, step: int, local_step_dir: str) -> None:
        """Hook invoked atomically BEFORE local GC runs: pins step and schedules async remote upload."""
        self.coordinator.pin_for_remote_upload(step)
        with self._lock:
            fut = self._executor.submit(self._run_upload, step, local_step_dir)
            self._futures[step] = fut

    def _run_upload(self, step: int, local_step_dir: str) -> RemoteUploadResult:
        try:
            res = self.adapter.upload_committed_step(local_step_dir)
            with self._lock:
                self._results[step] = res
            self.coordinator.complete_remote_upload(step, success=True)
            return res
        except Exception as exc:
            layout = "dir_rename" if self.adapter.backend.supports_atomic_dir_rename else "object_commit_pointer"
            err_res = RemoteUploadResult(
                global_step=step,
                attempt_id="",
                success=False,
                remote_layout=layout,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            with self._lock:
                self._results[step] = err_res
                local_frontier = self.coordinator.committed_frontier_step
                self._unacked_errors.append(
                    AsyncCheckpointError(
                        f"Remote upload failed for step {step} (local frontier={local_frontier} preserved): {exc}",
                        attempt_id=f"remote_step_{step}",
                        global_step=step,
                        role="remote_uploader",
                        failed_stage="remote_upload",
                        error_type=type(exc).__name__,
                        committed_frontier_step=self.coordinator.committed_frontier_step,
                    )
                )
            # Domain isolation: NEVER revoke local frontier; unpin local step so local GC can reclaim disk.
            self.coordinator.complete_remote_upload(step, success=False, error_message=str(exc))
            return err_res

    def in_flight_steps(self) -> list[int]:
        with self._lock:
            return sorted(s for s, fut in self._futures.items() if not fut.done())

    def poll(self) -> list[RemoteUploadResult]:
        done_results: list[RemoteUploadResult] = []
        with self._lock:
            done_steps = [s for s, fut in self._futures.items() if fut.done()]
            for s in done_steps:
                self._futures.pop(s, None)
                if s in self._results:
                    done_results.append(self._results[s])
            errors = list(self._unacked_errors)
            self._unacked_errors.clear()

        if errors:
            if self.remote_error_policy == "fail_fast":
                raise errors[0]
            for err in errors:
                logger.error("Remote upload error (local frontier preserved): %s", err)
        return done_results

    def drain(self, timeout_s: float = 300.0, *, on_exception: bool = False) -> list[RemoteUploadResult]:
        with self._lock:
            futs = list(self._futures.values())
        if futs:
            futures_wait(futs, timeout=min(timeout_s, 10.0) if on_exception else timeout_s)
        if on_exception:
            with self._lock:
                self._unacked_errors.clear()
            return list(self._results.values())
        return self.poll()

    def close(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
