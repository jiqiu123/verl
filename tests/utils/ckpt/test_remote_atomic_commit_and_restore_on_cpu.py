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

"""Fault-injection and end-to-end verification for S3/OSS/HDFS/Shared-POSIX remote atomic commit & restore."""

from __future__ import annotations

import io
import json
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl.utils.misc.fs import find_latest_ckpt_path
from verl.workers.engine.checkpoint_lifecycle import (
    COMMIT_FILENAME,
    AsyncCheckpointError,
    CheckpointCoordinator,
    ParticipantPlan,
    SaveStage,
    TrainerCheckpointCoordinator,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_file,
    read_commit_manifest,
)
from verl.workers.engine.remote_commit import (
    REMOTE_LATEST_FILENAME,
    AsyncRemoteUploader,
    LocalObjectStoreBackend,
    OssObjectRemoteBackend,
    PosixMirrorRemoteBackend,
    RemoteAtomicCommitAdapter,
    RemoteCommitConflictError,
    RemoteRestoreError,
    S3ObjectRemoteBackend,
    create_remote_backend,
)


def _commit_local_step(coord: CheckpointCoordinator, step: int, payload_val: float, attempt_id: str | None = None):
    """Create and locally COMMIT a real single-rank checkpoint with PyTorch tensor files."""
    p_actor = ParticipantPlan(
        role="actor",
        rank=0,
        world_size=1,
        backend="fsdp2_pt",
        saved_contents=("model", "optimizer", "extra"),
        required_files=("actor/model_world_size_1_rank_0.pt",),
        shared_file_owner=True,
    )
    p_driver = ParticipantPlan(
        role="driver",
        rank=0,
        world_size=1,
        backend="driver_pt",
        saved_contents=("dataloader",),
        required_files=("data.pt",),
        shared_file_owner=True,
    )
    plan, staging_dir = coord.create_attempt(
        global_step=step,
        participants=(p_actor, p_driver),
        attempt_id=attempt_id,
    )
    model_path = os.path.join(staging_dir, "actor", "model_world_size_1_rank_0.pt")
    torch.save({"weight": torch.full((16, 16), payload_val, dtype=torch.float32)}, model_path)
    fsync_file(model_path)

    data_path = os.path.join(staging_dir, "data.pt")
    torch.save({"step": step, "val": payload_val}, data_path)
    fsync_file(data_path)

    coord.record_receipt(
        WorkerSaveReceipt(
            run_id=plan.run_id,
            attempt_id=plan.attempt_id,
            global_step=step,
            role="actor",
            rank=0,
            world_size=1,
            storage_domain="local",
            stage=SaveStage.PERSISTED,
            files=(compute_file_artifact(model_path, staging_dir),),
            persisted_ts_ns=time.monotonic_ns(),
        )
    )
    stage = coord.record_receipt(
        WorkerSaveReceipt(
            run_id=plan.run_id,
            attempt_id=plan.attempt_id,
            global_step=step,
            role="driver",
            rank=0,
            world_size=1,
            storage_domain="local",
            stage=SaveStage.PERSISTED,
            files=(compute_file_artifact(data_path, staging_dir),),
            persisted_ts_ns=time.monotonic_ns(),
        )
    )
    assert stage == SaveStage.COMMITTED
    return plan


def test_remote_posix_pin_prevents_local_gc_under_keep1(tmp_path: Path):
    """Paused remote upload of step 1 MUST pin local step 1 against keep=1 GC until upload finishes."""
    local_root = str(tmp_path / "local")
    remote_root = str(tmp_path / "remote_posix")

    entered_upload = threading.Event()
    release_upload = threading.Event()

    def _hook(step: int, relpath: str) -> None:
        if step == 1 and relpath.endswith("model_world_size_1_rank_0.pt"):
            entered_upload.set()
            assert release_upload.wait(timeout=15.0)

    backend = PosixMirrorRemoteBackend(remote_root)
    adapter = RemoteAtomicCommitAdapter(backend, upload_hook=_hook)

    with CheckpointCoordinator(local_root, max_ckpt_to_keep=1) as coord:
        uploader = AsyncRemoteUploader(coord, adapter, remote_error_policy="fail_fast")
        coord.set_on_local_commit(uploader.on_local_commit)
        try:
            _commit_local_step(coord, step=1, payload_val=1.5)
            assert entered_upload.wait(timeout=10.0)
            assert 1 in coord.remote_pinned_steps

            # Commit step 2 while step 1 upload is paused -> keep=1 MUST NOT delete local step 1!
            _commit_local_step(coord, step=2, payload_val=2.5)
            assert os.path.isdir(os.path.join(local_root, "global_step_1"))
            assert os.path.isdir(os.path.join(local_root, "global_step_2"))

            # Release step 1 upload -> both commit remotely and local step 1 is retired cleanly!
            release_upload.set()
            uploader.drain(timeout_s=30.0)
            assert coord.remote_frontier_step == 2
            assert coord.remote_pinned_steps == set()
            assert not os.path.exists(os.path.join(local_root, "global_step_1"))
            assert os.path.isdir(os.path.join(local_root, "global_step_2"))
        finally:
            uploader.close()

    discovered = adapter.discover_remote_checkpoints()
    assert [d.global_step for d in discovered] == [2, 1]


def test_object_store_atomic_commit_conflict_and_numeric_9_vs_10(tmp_path: Path):
    """Object store uses immutable attempt prefixes + exclusive commit pointers; rejects late writers & sorts 10 > 9."""
    local_root = str(tmp_path / "local")
    remote_root = str(tmp_path / "remote_objstore")
    backend = LocalObjectStoreBackend(remote_root)
    adapter = RemoteAtomicCommitAdapter(backend)

    with CheckpointCoordinator(local_root, max_ckpt_to_keep=5) as coord:
        plan9 = _commit_local_step(coord, step=9, payload_val=9.0, attempt_id="step_9_good")
        plan10 = _commit_local_step(coord, step=10, payload_val=10.0, attempt_id="step_10_good")

        res9 = adapter.upload_committed_step(os.path.join(local_root, "global_step_9"))
        res10 = adapter.upload_committed_step(os.path.join(local_root, "global_step_10"))
        assert res9.success and res9.remote_layout == "object_commit_pointer"
        assert res10.success and res10.remote_layout == "object_commit_pointer"

        # Idempotent re-upload of exact same attempt_id MUST succeed
        res10_dup = adapter.upload_committed_step(os.path.join(local_root, "global_step_10"))
        assert res10_dup.success

        # Stale/corrupted latest_remote_checkpoint.json pointing to 9 MUST NOT fool numeric discovery!
        backend.put_bytes(
            json.dumps({"global_step": 9, "attempt_id": plan9.attempt_id}).encode("utf-8"),
            REMOTE_LATEST_FILENAME,
            overwrite=True,
        )
        discovered = adapter.discover_remote_checkpoints()
        assert [d.global_step for d in discovered] == [10, 9]
        assert discovered[0].attempt_id == plan10.attempt_id

        # Simulate a late writer from a different attempt_id trying to overwrite remote step 10
        rogue_local = tmp_path / "rogue_step_10"
        shutil.copytree(os.path.join(local_root, "global_step_10"), rogue_local)
        rogue_manifest = json.loads((rogue_local / COMMIT_FILENAME).read_text(encoding="utf-8"))
        rogue_manifest["attempt_id"] = "step_10_late_rogue"
        (rogue_local / COMMIT_FILENAME).write_text(json.dumps(rogue_manifest), encoding="utf-8")

        with pytest.raises(RemoteCommitConflictError):
            adapter.upload_committed_step(str(rogue_local))

        # Original step 10 commit pointer remains byte-identical & intact
        ptr = json.loads(backend.get_bytes(f"commits/global_step_10.{COMMIT_FILENAME}").decode("utf-8"))
        assert ptr["attempt_id"] == plan10.attempt_id
        assert not backend.exists("attempts/step_10_late_rogue")


def test_remote_upload_failure_never_revokes_local_frontier(tmp_path: Path):
    """Strict fault-domain isolation: mid-upload remote failure keeps local frontier intact and unpins GC."""
    local_root = str(tmp_path / "local")
    remote_root = str(tmp_path / "remote_fail")

    def _fail_on_step2(step: int, relpath: str) -> None:
        if step == 2:
            raise ConnectionError("simulated S3/HDFS network outage")

    backend = LocalObjectStoreBackend(remote_root)
    adapter = RemoteAtomicCommitAdapter(backend, upload_hook=_fail_on_step2)

    with CheckpointCoordinator(local_root, max_ckpt_to_keep=1) as coord:
        uploader = AsyncRemoteUploader(coord, adapter, remote_error_policy="log_and_keep_local")
        coord.set_on_local_commit(uploader.on_local_commit)
        try:
            _commit_local_step(coord, step=1, payload_val=1.0)
            uploader.drain(timeout_s=15.0)
            assert coord.committed_frontier_step == 1
            assert coord.remote_frontier_step == 1

            _commit_local_step(coord, step=2, payload_val=2.0)
            uploader.drain(timeout_s=15.0)

            # Local frontier stays 2 (never revoked!), remote frontier stays 1, step 2 unpinned!
            assert coord.committed_frontier_step == 2
            assert coord.remote_frontier_step == 1
            assert 2 in coord.remote_failed_steps
            assert "simulated S3/HDFS network outage" in coord.remote_failed_steps[2]
            assert coord.remote_pinned_steps == set()
            assert os.path.isdir(os.path.join(local_root, "global_step_2"))
            assert not os.path.exists(os.path.join(local_root, "global_step_1"))
        finally:
            uploader.close()

    # Verify fail_fast policy surfaces AsyncCheckpointError with preserved local frontier
    local_root2 = str(tmp_path / "local_ff")
    with CheckpointCoordinator(local_root2, max_ckpt_to_keep=1) as coord2:
        uploader2 = AsyncRemoteUploader(coord2, adapter, remote_error_policy="fail_fast")
        coord2.set_on_local_commit(uploader2.on_local_commit)
        try:
            _commit_local_step(coord2, step=2, payload_val=2.0)
            with pytest.raises(AsyncCheckpointError) as exc_info:
                uploader2.drain(timeout_s=15.0)
            assert exc_info.value.committed_frontier_step == 2
            assert coord2.committed_frontier_step == 2
        finally:
            uploader2.close()


@pytest.mark.parametrize("layout", ["dir_rename", "object_commit_pointer"])
def test_remote_restore_sha256_corruption_falls_back_to_intact_step(tmp_path: Path, layout: str):
    """Single-byte bit-flip in remote step 10 is caught by SHA-256 verification and falls back to intact step 9."""
    local_src = str(tmp_path / f"local_src_{layout}")
    remote_root = str(tmp_path / f"remote_{layout}")
    local_dst = str(tmp_path / f"local_restored_{layout}")

    backend = PosixMirrorRemoteBackend(remote_root) if layout == "dir_rename" else LocalObjectStoreBackend(remote_root)
    adapter = RemoteAtomicCommitAdapter(backend)

    with CheckpointCoordinator(local_src, max_ckpt_to_keep=5) as coord:
        _commit_local_step(coord, step=9, payload_val=9.25)
        _commit_local_step(coord, step=10, payload_val=10.75)
        adapter.upload_committed_step(os.path.join(local_src, "global_step_9"))
        adapter.upload_committed_step(os.path.join(local_src, "global_step_10"))

    # Corrupt 1 byte in remote step 10's model shard!
    discovered = adapter.discover_remote_checkpoints()
    info10 = discovered[0]
    assert info10.global_step == 10
    corrupt_target = os.path.join(remote_root, info10.base_prefix, "actor", "model_world_size_1_rank_0.pt")
    raw = bytearray(Path(corrupt_target).read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    Path(corrupt_target).write_bytes(bytes(raw))

    # Cold restore onto an empty local disk MUST reject corrupted step 10 and cleanly restore step 9!
    restored_dir, restored_info = adapter.restore_latest_remote_checkpoint(local_dst)
    assert restored_info.global_step == 9
    assert restored_dir.endswith("global_step_9")
    assert find_latest_ckpt_path(local_dst) == restored_dir
    assert os.listdir(os.path.join(local_dst, ".restore_staging")) == []

    loaded_model = torch.load(os.path.join(restored_dir, "actor", "model_world_size_1_rank_0.pt"), weights_only=False)
    assert torch.equal(loaded_model["weight"], torch.full((16, 16), 9.25, dtype=torch.float32))
    loaded_data = torch.load(os.path.join(restored_dir, "data.pt"), weights_only=False)
    assert loaded_data == {"step": 9, "val": 9.25}

    # If step 9 is also corrupted, restore MUST fail loudly with RemoteRestoreError
    info9 = discovered[1]
    corrupt_target9 = os.path.join(remote_root, info9.base_prefix, "data.pt")
    Path(corrupt_target9).write_bytes(b"truncated")
    with pytest.raises(RemoteRestoreError):
        adapter.restore_latest_remote_checkpoint(str(tmp_path / f"local_all_bad_{layout}"))


def test_s3_and_oss_conditional_put_wire_contracts(tmp_path: Path):
    """Verify S3 IfNoneMatch='*' and OSS x-oss-forbid-overwrite='true' adapters enforce exclusive commit semantics."""

    class _FakeS3Error(Exception):
        def __init__(self, code: str):
            super().__init__(code)
            self.response = {"Error": {"Code": code}}

    class _FakeS3Client:
        def __init__(self):
            self.objects: dict[str, bytes] = {}

        def upload_file(self, filename: str, bucket: str, key: str):
            self.objects[key] = Path(filename).read_bytes()

        def download_file(self, bucket: str, key: str, filename: str):
            if key not in self.objects:
                raise _FakeS3Error("NoSuchKey")
            Path(filename).write_bytes(self.objects[key])

        def put_object(self, *, Bucket: str, Key: str, Body: bytes, IfNoneMatch: str | None = None):
            if IfNoneMatch == "*" and Key in self.objects:
                raise _FakeS3Error("PreconditionFailed")
            self.objects[Key] = Body

        def get_object(self, *, Bucket: str, Key: str):
            if Key not in self.objects:
                raise _FakeS3Error("NoSuchKey")
            return {"Body": io.BytesIO(self.objects[Key])}

        def head_object(self, *, Bucket: str, Key: str):
            if Key not in self.objects:
                raise _FakeS3Error("404")
            return {}

        def list_objects_v2(self, *, Bucket: str, Prefix: str = "", Delimiter: str = "", ContinuationToken=None):
            contents = [{"Key": k} for k in sorted(self.objects) if k.startswith(Prefix)]
            return {"Contents": contents, "CommonPrefixes": [], "IsTruncated": False}

        def delete_objects(self, *, Bucket: str, Delete: dict):
            for obj in Delete.get("Objects", []):
                self.objects.pop(obj["Key"], None)

    class _FakeOssError(Exception):
        def __init__(self, code: str, status: int):
            super().__init__(code)
            self.code = code
            self.status = status

    class _FakeOssBucket:
        def __init__(self):
            self.objects: dict[str, bytes] = {}

        def put_object_from_file(self, key: str, filename: str):
            self.objects[key] = Path(filename).read_bytes()

        def get_object_to_file(self, key: str, filename: str):
            if key not in self.objects:
                raise _FakeOssError("NoSuchKey", 404)
            Path(filename).write_bytes(self.objects[key])

        def put_object(self, key: str, data: bytes, headers=None):
            if headers and headers.get("x-oss-forbid-overwrite") == "true" and key in self.objects:
                raise _FakeOssError("FileAlreadyExists", 409)
            self.objects[key] = data

        def get_object(self, key: str):
            if key not in self.objects:
                raise _FakeOssError("NoSuchKey", 404)
            return io.BytesIO(self.objects[key])

        def object_exists(self, key: str) -> bool:
            return key in self.objects

        def list_objects(self, prefix: str = "", delimiter: str = "", marker: str = ""):
            objs = [SimpleNamespace(key=k) for k in sorted(self.objects) if k.startswith(prefix)]
            return SimpleNamespace(object_list=objs, prefix_list=[], is_truncated=False, next_marker="")

        def batch_delete_objects(self, keys: list[str]):
            for k in keys:
                self.objects.pop(k, None)

    local_src = str(tmp_path / "src_cloud")
    with CheckpointCoordinator(local_src, max_ckpt_to_keep=5) as coord:
        _commit_local_step(coord, step=1, payload_val=3.5)
        _commit_local_step(coord, step=2, payload_val=4.5)
        _commit_local_step(coord, step=3, payload_val=5.5)

    for name, backend in (
        ("s3", S3ObjectRemoteBackend("s3://test-bucket/verl-ckpts", client=_FakeS3Client())),
        ("oss", OssObjectRemoteBackend("oss://test-bucket/verl-ckpts", bucket_client=_FakeOssBucket())),
    ):
        adapter = RemoteAtomicCommitAdapter(backend, max_remote_ckpt_to_keep=2)
        for s in (1, 2, 3):
            res = adapter.upload_committed_step(os.path.join(local_src, f"global_step_{s}"))
            assert res.success and res.remote_layout == "object_commit_pointer"

        # max_remote_ckpt_to_keep=2 MUST prune step 1 and retain [3, 2]
        assert [d.global_step for d in adapter.discover_remote_checkpoints()] == [3, 2]

        # Exclusive put conflict check
        with pytest.raises(FileExistsError):
            backend.put_bytes(b"conflict", f"commits/global_step_3.{COMMIT_FILENAME}", overwrite=False)

        # Full verified restore onto clean directory
        dst = str(tmp_path / f"restore_{name}")
        restored_dir, info = adapter.restore_latest_remote_checkpoint(dst)
        assert info.global_step == 3
        loaded = torch.load(os.path.join(restored_dir, "actor", "model_world_size_1_rank_0.pt"), weights_only=False)
        assert torch.equal(loaded["weight"], torch.full((16, 16), 5.5, dtype=torch.float32))


def test_trainer_coordinator_remote_e2e_and_opt_in_fail_fast(tmp_path: Path):
    """TrainerCheckpointCoordinator keeps fail-fast when off, and runs full remote commit/restore when enabled."""
    local_dir = str(tmp_path / "trainer_local")
    remote_uri = f"objstore://{tmp_path / 'trainer_remote'}"

    class _FakeWG:
        world_size = 1

        def save_checkpoint_coordinated(self, local_path, staging_root, run_id, attempt_id, global_step, role, domain):
            os.makedirs(local_path, exist_ok=True)
            mpath = os.path.join(local_path, "model_world_size_1_rank_0.pt")
            opath = os.path.join(local_path, "optim_world_size_1_rank_0.pt")
            epath = os.path.join(local_path, "extra_state_world_size_1_rank_0.pt")
            cpath = os.path.join(local_path, "fsdp_config.json")
            torch.save({"w": torch.full((4, 4), float(global_step))}, mpath)
            torch.save({"opt": global_step}, opath)
            torch.save({"step": global_step}, epath)
            Path(cpath).write_text('{"FSDP_version": 2, "world_size": 1}', encoding="utf-8")
            files = tuple(compute_file_artifact(p, staging_root) for p in (mpath, opath, epath, cpath))
            return [
                WorkerSaveReceipt(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    global_step=global_step,
                    role=role,
                    rank=0,
                    world_size=1,
                    storage_domain=domain,
                    stage=SaveStage.PERSISTED,
                    files=files,
                    persisted_ts_ns=time.monotonic_ns(),
                )
            ]

    class _FakeDL:
        def __init__(self, step: int = 0):
            self.step = step

        def state_dict(self):
            return {"dl_step": self.step}

    def _make_trainer(*, remote_enabled: bool, default_hdfs_dir: str | None = None, remote_uri_cfg: str | None = None):
        cfg = OmegaConf.create(
            {
                "trainer": {
                    "default_local_dir": local_dir,
                    "default_hdfs_dir": default_hdfs_dir,
                    "max_actor_ckpt_to_keep": 1,
                    "max_critic_ckpt_to_keep": None,
                },
                "actor_rollout_ref": {
                    "actor": {
                        "strategy": "fsdp2",
                        "checkpoint": {
                            "save_contents": ["model", "optimizer", "extra"],
                            "load_contents": ["model", "optimizer", "extra"],
                            "async_save": False,
                            "coordinated_commit": True,
                            "async_error_policy": "fail_fast",
                            "remote_commit_enabled": remote_enabled,
                            "remote_checkpoint_uri": remote_uri_cfg,
                            "remote_error_policy": "fail_fast",
                            "max_remote_ckpt_to_keep": 2,
                        },
                    }
                },
            }
        )
        return SimpleNamespace(
            config=cfg,
            use_critic=False,
            actor_rollout_wg=_FakeWG(),
            critic_wg=None,
            train_dataloader=_FakeDL(0),
            global_steps=0,
            checkpoint_callback=None,
        )

    # Gate 1: default_hdfs_dir with remote_commit_enabled=False MUST still fail fast
    bad_trainer = _make_trainer(remote_enabled=False, default_hdfs_dir="hdfs://nn/ckpts")
    with pytest.raises(NotImplementedError):
        TrainerCheckpointCoordinator(bad_trainer).ensure()

    # Gate 2: remote_commit_enabled=True commits locally + asynchronously to remote, then restores after local wipe!
    trainer = _make_trainer(remote_enabled=True, remote_uri_cfg=remote_uri)
    tcoord = TrainerCheckpointCoordinator(trainer)
    for step in (1, 2):
        trainer.global_steps = step
        trainer.train_dataloader.step = step
        tcoord.save_checkpoint()
    tcoord.drain(timeout_s=30.0)

    # Wipe entire local checkpoint directory (simulating node replacement / ephemeral NVMe loss!)
    shutil.rmtree(local_dir)
    assert not os.path.exists(local_dir)

    # Brand-new TrainerCheckpointCoordinator restores global_step_2 from remote with full SHA-256 verification!
    trainer2 = _make_trainer(remote_enabled=True, remote_uri_cfg=remote_uri)
    tcoord2 = TrainerCheckpointCoordinator(trainer2)
    restored = tcoord2.restore_latest_from_remote(required_artifact_kind="resumable_train")
    assert restored is not None and restored.endswith("global_step_2")
    assert find_latest_ckpt_path(local_dir) == restored
    assert read_commit_manifest(restored)["global_step"] == 2
    assert torch.equal(
        torch.load(os.path.join(restored, "actor", "model_world_size_1_rank_0.pt"), weights_only=False)["w"],
        torch.full((4, 4), 2.0),
    )

    # Verify create_remote_backend URI dispatch
    assert create_remote_backend(f"file://{tmp_path / 'f_be'}").supports_atomic_dir_rename is True
    assert create_remote_backend(f"objstore://{tmp_path / 'o_be'}").supports_atomic_dir_rename is False
    assert create_remote_backend("hdfs://namenode:8020/ckpts").supports_atomic_dir_rename is True
