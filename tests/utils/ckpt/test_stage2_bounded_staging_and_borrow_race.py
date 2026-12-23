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

"""Stage 2 (PR #2) gate tests: bounded staging admission, offload borrow fence & spawn writer race."""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
from pathlib import Path

import pytest
import torch

from verl.workers.engine.bounded_staging import (
    IsolatedSpawnWriter,
    NodeMemoryAdmissionController,
    OffloadBorrowRegistry,
    read_cgroup_v2_memory_stats,
)
from verl.workers.engine.checkpoint_lifecycle import (
    CheckpointCoordinator,
    ParticipantPlan,
    SaveStage,
    read_commit_manifest,
)


def _tensor_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def test_cgroup_v2_accounting_and_dual_watermark_admission():
    stats = read_cgroup_v2_memory_stats()
    # On Linux cgroup v2 hosts/containers, memory.current is readable as a positive integer.
    if os.path.isfile("/sys/fs/cgroup/memory.current"):
        assert stats["current_bytes"] is not None and stats["current_bytes"] > 0

    mb = 1024 * 1024
    pressure = {"ratio_cur": 200 * mb, "ratio_max": 1000 * mb}  # 20% usage (below low watermark)
    ctrl = NodeMemoryAdmissionController(
        initial_pool_bytes=4 * mb,
        max_pool_bytes=16 * mb,
        headroom_bytes=0,
        low_watermark_ratio=0.65,
        high_watermark_ratio=0.85,
        memory_probe_fn=lambda: (pressure["ratio_cur"], pressure["ratio_max"]),
    )
    assert ctrl.current_pool_limit == 4 * mb

    # Cold-start pool expands smoothly up to 8 MiB when memory usage is below low watermark.
    g1 = ctrl.acquire(8 * mb, timeout_s=5.0)
    assert ctrl.current_pool_limit >= 8 * mb
    assert ctrl.reserved_bytes == 8 * mb
    ctrl.release(g1)

    # Under high watermark pressure (90%), pool contracts back toward initial_pool_bytes.
    pressure["ratio_cur"] = 900 * mb
    g2 = ctrl.acquire(2 * mb, timeout_s=5.0)
    assert ctrl.current_pool_limit == 4 * mb
    # Requesting 3 MiB while 2 MiB is held under 4 MiB contracted limit must block until released.
    with pytest.raises(TimeoutError):
        ctrl.acquire(3 * mb, timeout_s=0.05)
    ctrl.release(g2)


def test_extreme_race_ring1_paused_writer_immediate_offload_reshard_mutation(tmp_path: Path):
    """Extreme race gate: ring depth=1, paused spawn writer, immediate offload/reshard/in-place mutation."""
    root_dir = str(tmp_path / "stage2_race_root")
    os.makedirs(root_dir, exist_ok=True)

    torch.manual_seed(2026)
    live_param = torch.randn(256, 256, dtype=torch.float32)  # 256 KiB
    live_optim = torch.randn(256, 256, dtype=torch.float32)  # 256 KiB
    expected_param_bytes = _tensor_bytes(live_param)
    expected_optim_bytes = _tensor_bytes(live_optim)

    # Ring depth = 1: max_pool_bytes holds exactly 1 epoch (~512 KiB), forcing backpressure on epoch 2.
    epoch_bytes = live_param.numel() * live_param.element_size() + live_optim.numel() * live_optim.element_size()
    admission = NodeMemoryAdmissionController(
        initial_pool_bytes=epoch_bytes,
        max_pool_bytes=epoch_bytes,
        headroom_bytes=0,
        memory_probe_fn=lambda: (100 * 1024 * 1024, 1000 * 1024 * 1024),
    )

    # Strict 4-sequence-point offload borrow registry (blocking write fence mode).
    borrow_reg = OffloadBorrowRegistry(allow_cow_fallback=False)
    lease_p = borrow_reg.begin_borrow("actor.weight", live_param)
    lease_o = borrow_reg.begin_borrow("actor.exp_avg", live_optim)

    ctx = mp.get_context("spawn")
    writer_entered = ctx.Event()
    writer_release = ctx.Event()

    writer = IsolatedSpawnWriter(
        admission=admission,
        nice_value=19,
        barrier_entered_event=writer_entered,
        barrier_release_event=writer_release,
    )
    try:
        # Verify true process isolation & low-priority scheduling outside training GIL.
        assert writer.writer_pid != os.getpid()
        assert writer.writer_nice == 19

        coord = CheckpointCoordinator(root_path=root_dir, run_id="stage2_run", max_ckpt_to_keep=2)
        try:
            participants = [
                ParticipantPlan(
                    role="actor",
                    rank=0,
                    world_size=1,
                    backend="fsdp2_pt",
                    saved_contents=("model", "optimizer"),
                    required_files=("actor/model_world_size_1_rank_0.pt",),
                )
            ]
            plan1, stg1 = coord.create_attempt(1, participants, artifact_kind="resumable_train")

            # Pack borrowed tensors into memfd_create and hand FD to spawn writer; release leases once copied!
            frozen1 = writer.submit_state_dict(
                tensors={"weight": lease_p.tensor, "exp_avg": lease_o.tensor},
                save_path=os.path.join(stg1, "actor", "model_world_size_1_rank_0.pt"),
                staging_root=stg1,
                run_id=plan1.run_id,
                attempt_id=plan1.attempt_id,
                global_step=1,
                role="actor",
            )
            assert frozen1.stage == SaveStage.SOURCE_FROZEN
            assert writer_entered.wait(timeout=15), "Spawn writer did not reach deterministic barrier"

            # While spawn writer is PAUSED before disk I/O AND ring depth=1 is FULL:
            # 1) Test write-fence blocks mutator until borrow leases release.
            mutator_completed = threading.Event()

            def _simulated_offload_reshard_update():
                new_ver = borrow_reg.before_mutate("actor.weight", timeout_s=10)
                assert new_ver == 1
                borrow_reg.before_mutate("actor.exp_avg", timeout_s=10)
                # Aggressive in-place offload/reshard/optimizer mutation right after fence clears!
                live_param.mul_(-3.5).add_(42.0)
                live_optim.fill_(999.0)
                mutator_completed.set()

            mut_thread = threading.Thread(target=_simulated_offload_reshard_update)
            mut_thread.start()
            assert not mutator_completed.wait(timeout=0.05), "Mutator bypassed active ReadOnlyBorrowLease fence!"

            # Release borrow leases (memfd_create snapshot is already isolated in OS kernel page!)
            borrow_reg.release_lease(lease_p)
            borrow_reg.release_lease(lease_o)
            assert mutator_completed.wait(timeout=5), "Mutator remained stuck after borrow leases released"
            mut_thread.join(timeout=5)
            assert borrow_reg.fence_wait_count >= 1

            # 2) While ring depth=1 is still full (writer paused), submitting step 2 MUST block on admission!
            plan2, stg2 = coord.create_attempt(2, participants, artifact_kind="resumable_train")
            step2_done = threading.Event()
            step2_receipt_box: list = []

            def _submit_step2():
                rec2_f = writer.submit_state_dict(
                    tensors={"weight": live_param, "exp_avg": live_optim},
                    save_path=os.path.join(stg2, "actor", "model_world_size_1_rank_0.pt"),
                    staging_root=stg2,
                    run_id=plan2.run_id,
                    attempt_id=plan2.attempt_id,
                    global_step=2,
                    role="actor",
                )
                step2_receipt_box.append(rec2_f)
                step2_done.set()

            s2_thread = threading.Thread(target=_submit_step2)
            s2_thread.start()
            assert not step2_done.wait(timeout=0.05), "Ring depth=1 failed to backpressure epoch 2!"
            assert admission.peak_reserved_bytes == epoch_bytes

            # Release spawn writer barrier -> step 1 persists & frees ring slot -> step 2 proceeds!
            writer_release.set()
            assert step2_done.wait(timeout=15), "Epoch 2 did not unblock after epoch 1 released ring slot"
            s2_thread.join(timeout=5)
            assert step2_receipt_box[0].backpressure_ms > 0.0
            assert admission.peak_reserved_bytes == epoch_bytes

            recs = writer.wait([plan1.attempt_id, plan2.attempt_id], timeout_s=30)
            assert len(recs) == 2 and all(r.stage == SaveStage.PERSISTED for r in recs)

            for r in recs:
                assert coord.record_receipt(r) == SaveStage.COMMITTED

            # Verify step 1 on disk is 100% bit-exact to PRE-MUTATION live tensors!
            step1_dir = os.path.join(root_dir, "global_step_1")
            assert read_commit_manifest(step1_dir) is not None
            restored_step1 = torch.load(
                os.path.join(step1_dir, "actor", "model_world_size_1_rank_0.pt"), weights_only=False
            )
            assert _tensor_bytes(restored_step1["weight"]) == expected_param_bytes
            assert _tensor_bytes(restored_step1["exp_avg"]) == expected_optim_bytes

            # Verify step 2 on disk matches MUTATED tensors!
            restored_step2 = torch.load(
                os.path.join(root_dir, "global_step_2", "actor", "model_world_size_1_rank_0.pt"),
                weights_only=False,
            )
            assert _tensor_bytes(restored_step2["weight"]) == _tensor_bytes(live_param)
            assert _tensor_bytes(restored_step2["exp_avg"]) == _tensor_bytes(live_optim)
            assert admission.reserved_bytes == 0
        finally:
            coord.close()
    finally:
        writer.close()


def test_borrow_cow_fallback_preserves_snapshot_without_blocking_mutator():
    t = torch.arange(1024, dtype=torch.float32)
    expected = _tensor_bytes(t)
    reg = OffloadBorrowRegistry(allow_cow_fallback=True)
    lease = reg.begin_borrow("p", t)
    new_ver = reg.before_mutate("p")
    assert new_ver == 1
    assert lease.copied_on_write is True
    assert reg.cow_fallback_count == 1
    t.zero_()
    assert _tensor_bytes(lease.tensor) == expected
    reg.release_lease(lease)
