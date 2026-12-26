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
import socket
import subprocess
import sys
import threading
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tokenizers import Tokenizer as HfCoreTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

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
    WorkerSaveReceipt,
    read_commit_manifest,
)
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager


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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_tiny_qwen_cfg() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        architectures=["Qwen2ForCausalLM"],
    )


def _make_synthetic_tok() -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<pad>": 1, "<bos>": 2, "<eos>": 3}
    for i in range(4, 128):
        vocab[f"tok_{i}"] = i
    backend = HfCoreTokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )


def _fsdp2_spawn_save_worker(rank: int, world_size: int, port: int, work_dir: str, out_q: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    mgr: FSDPCheckpointManager | None = None
    coord: CheckpointCoordinator | None = None
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))
        torch.manual_seed(777)
        model = Qwen2ForCausalLM(_make_tiny_qwen_cfg()).to(dtype=torch.bfloat16, device="cuda")
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)

        torch.manual_seed(100 + rank)
        for _ in range(2):
            inp = torch.randint(0, 128, (2, 8), device="cuda")
            model(input_ids=inp, labels=inp).loss.backward()
            opt.step()
            opt.zero_grad()
            sched.step()
        torch.cuda.synchronize()

        from verl.workers.engine.fsdp.utils.fsdp_utils import get_fsdp_full_state_dict

        full_ref = get_fsdp_full_state_dict(model, offload_to_cpu=True, rank0_only=True)
        if rank == 0:
            torch.save(full_ref, os.path.join(work_dir, "full_ref_weights.pt"))
        del full_ref

        cfg = OmegaConf.create(
            {
                "save_contents": ["model", "optimizer", "extra"],
                "load_contents": ["model", "optimizer", "extra"],
                "async_save": True,
                "coordinated_commit": True,
                "use_spawn_writer": True,
                "staging_budget_mb": 256,
                "writer_nice": 19,
                "use_offload_borrow": True,
            }
        )
        mgr = FSDPCheckpointManager(
            model=model,
            optimizer=opt,
            lr_scheduler=sched,
            processing_class=_make_synthetic_tok(),
            checkpoint_config=cfg,
        )

        # 1) Save synchronous reference
        sync_root = os.path.join(work_dir, "sync_ref")
        sync_actor = os.path.join(sync_root, "global_step_1", "actor")
        os.makedirs(sync_actor, exist_ok=True)
        sync_rec = mgr.save_checkpoint_coordinated(
            local_path=sync_actor,
            staging_root=os.path.join(sync_root, "global_step_1"),
            run_id="s2_sync",
            attempt_id="s2_sync_1",
            global_step=1,
            role="actor",
        )
        assert sync_rec.stage == SaveStage.PERSISTED

        # 2) Save via PR #2 IsolatedSpawnWriter + bounded memfd staging
        async_root = os.path.join(work_dir, "spawn_async")
        pinfo_box: list = [None]
        if rank == 0:
            coord = CheckpointCoordinator(async_root, run_id="s2_spawn", max_ckpt_to_keep=2)
            parts = [
                ParticipantPlan(
                    role="actor",
                    rank=r,
                    world_size=world_size,
                    backend="fsdp2_pt",
                    saved_contents=("model", "optimizer", "extra"),
                    required_files=(
                        f"actor/model_world_size_{world_size}_rank_{r}.pt",
                        f"actor/optim_world_size_{world_size}_rank_{r}.pt",
                        f"actor/extra_state_world_size_{world_size}_rank_{r}.pt",
                        *(("actor/fsdp_config.json",) if r == 0 else ()),
                    ),
                    shared_file_owner=(r == 0),
                )
                for r in range(world_size)
            ]
            plan, stg = coord.create_attempt(1, parts, artifact_kind="resumable_train")
            pinfo_box[0] = {"run_id": plan.run_id, "attempt_id": plan.attempt_id, "staging_dir": stg}
        dist.broadcast_object_list(pinfo_box, src=0)
        pinfo = pinfo_box[0]

        frozen = mgr.save_checkpoint_async(
            local_path=os.path.join(pinfo["staging_dir"], "actor"),
            staging_root=pinfo["staging_dir"],
            run_id=pinfo["run_id"],
            attempt_id=pinfo["attempt_id"],
            global_step=1,
            role="actor",
        )
        assert frozen.stage == SaveStage.SOURCE_FROZEN
        assert mgr._spawn_writer is not None
        writer_pid = mgr._spawn_writer.writer_pid
        writer_nice = mgr._spawn_writer.writer_nice
        assert writer_pid != os.getpid()
        assert writer_nice == 19

        # Immediately mutate live GPU weights & optimizer state after SOURCE_FROZEN!
        with torch.no_grad():
            for p in model.parameters():
                p.add_(9.5)
        for st in opt.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    v.add_(5.0)
        torch.cuda.synchronize()

        persisted = mgr.wait_async_saves([pinfo["attempt_id"]], timeout_s=120)[0]
        assert persisted.stage == SaveStage.PERSISTED, persisted
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, persisted.to_dict())
        if rank == 0:
            assert coord is not None
            stage = None
            for rd in gathered:
                stage = coord.record_receipt(WorkerSaveReceipt.from_dict(rd))
            assert stage == SaveStage.COMMITTED
            assert read_commit_manifest(os.path.join(async_root, "global_step_1")) is not None
        dist.barrier()
        out_q.put({"ok": True, "rank": rank, "writer_pid": writer_pid, "writer_nice": writer_nice})
    except BaseException as exc:  # noqa: BLE001
        import traceback

        out_q.put({"ok": False, "rank": rank, "error": f"{exc}\n{traceback.format_exc()}"})
    finally:
        if mgr is not None:
            mgr.close_async_writer()
        if coord is not None:
            coord.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _fsdp2_spawn_restore_worker(rank: int, world_size: int, port: int, work_dir: str, out_q: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))

        def _load_one(actor_dir: str):
            torch.manual_seed(9999)
            m = Qwen2ForCausalLM(_make_tiny_qwen_cfg()).to(dtype=torch.bfloat16, device="cuda")
            for layer in m.model.layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(m, mesh=mesh)
            o = torch.optim.AdamW(m.parameters(), lr=1e-3)
            s = torch.optim.lr_scheduler.StepLR(o, step_size=1, gamma=0.9)
            c = OmegaConf.create(
                {"save_contents": ["model", "optimizer", "extra"], "load_contents": ["model", "optimizer", "extra"]}
            )
            FSDPCheckpointManager(model=m, optimizer=o, lr_scheduler=s, checkpoint_config=c).load_checkpoint(actor_dir)
            return m, o, s

        m_sync, o_sync, _ = _load_one(os.path.join(work_dir, "sync_ref", "global_step_1", "actor"))
        m_spawn, o_spawn, _ = _load_one(os.path.join(work_dir, "spawn_async", "global_step_1", "actor"))

        # Bit-exact parameter comparison across all local DTensor shards
        for (kn, ps), (_, pa) in zip(
            sorted(m_sync.named_parameters()), sorted(m_spawn.named_parameters()), strict=True
        ):
            ls = ps.to_local() if hasattr(ps, "to_local") else ps
            la = pa.to_local() if hasattr(pa, "to_local") else pa
            assert _tensor_bytes(ls) == _tensor_bytes(la), f"Param mismatch at {kn}"

        # Bit-exact optimizer state comparison
        sd_s = o_sync.state_dict()
        sd_a = o_spawn.state_dict()
        assert sd_s["param_groups"] == sd_a["param_groups"]
        assert set(sd_s["state"].keys()) == set(sd_a["state"].keys())
        for k in sd_s["state"]:
            for sk in sd_s["state"][k]:
                vs, va = sd_s["state"][k][sk], sd_a["state"][k][sk]
                if isinstance(vs, torch.Tensor):
                    vs_l = vs.to_local() if hasattr(vs, "to_local") else vs
                    va_l = va.to_local() if hasattr(va, "to_local") else va
                    assert _tensor_bytes(vs_l) == _tensor_bytes(va_l), f"Optim mismatch at {k}.{sk}"

        # 1 real non-zero grad step produces identical post-step weights
        torch.manual_seed(555 + rank)
        inp = torch.randint(0, 128, (2, 8), device="cuda")
        m_sync(input_ids=inp, labels=inp).loss.backward()
        o_sync.step()
        m_spawn(input_ids=inp, labels=inp).loss.backward()
        o_spawn.step()
        for (kn, ps), (_, pa) in zip(
            sorted(m_sync.named_parameters()), sorted(m_spawn.named_parameters()), strict=True
        ):
            ls = ps.to_local() if hasattr(ps, "to_local") else ps
            la = pa.to_local() if hasattr(pa, "to_local") else pa
            assert _tensor_bytes(ls) == _tensor_bytes(la), f"Post-step mismatch at {kn}"

        dist.barrier()
        out_q.put({"ok": True, "rank": rank})
    except BaseException as exc:  # noqa: BLE001
        import traceback

        out_q.put({"ok": False, "rank": rank, "error": f"{exc}\n{traceback.format_exc()}"})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs")
def test_fsdp2_2gpu_spawn_writer_live_mutation_byte_exact_and_model_merger(tmp_path: Path):
    work_dir = str(tmp_path / "fsdp2_spawn_fidelity")
    os.makedirs(work_dir, exist_ok=True)
    ctx = mp.get_context("spawn")

    port1 = _find_free_port()
    q1: mp.Queue = ctx.Queue()
    p1s = [ctx.Process(target=_fsdp2_spawn_save_worker, args=(r, 2, port1, work_dir, q1)) for r in range(2)]
    for p in p1s:
        p.start()
    for p in p1s:
        p.join(timeout=180)
        assert p.exitcode == 0
    for _ in range(2):
        res = q1.get(timeout=10)
        assert res["ok"], res.get("error")

    port2 = _find_free_port()
    q2: mp.Queue = ctx.Queue()
    p2s = [ctx.Process(target=_fsdp2_spawn_restore_worker, args=(r, 2, port2, work_dir, q2)) for r in range(2)]
    for p in p2s:
        p.start()
    for p in p2s:
        p.join(timeout=180)
        assert p.exitcode == 0
    for _ in range(2):
        res = q2.get(timeout=10)
        assert res["ok"], res.get("error")

    # Verify unmodified verl.model_merger exports PR #2 spawn-written checkpoint bit-exact!
    merged_dir = os.path.join(work_dir, "merged_hf")
    cmd = [
        sys.executable,
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        "fsdp",
        "--local_dir",
        os.path.join(work_dir, "spawn_async", "global_step_1", "actor"),
        "--target_dir",
        merged_dir,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"model_merger failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    merged_model = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.bfloat16)
    ref_sd = torch.load(os.path.join(work_dir, "full_ref_weights.pt"), map_location="cpu", weights_only=False)
    merged_sd = merged_model.state_dict()
    assert set(ref_sd.keys()) == set(merged_sd.keys())
    for k in sorted(ref_sd.keys()):
        assert _tensor_bytes(ref_sd[k]) == _tensor_bytes(merged_sd[k]), f"model_merger mismatch on {k}"


def test_stage2b_streaming_ring_bounded_multi_chunk_and_reuse(tmp_path: Path):
    """Stage 2B gate: stream >4 MiB mixed-dtype state through a 1 MiB (2x512 KiB) reusable memfd ring."""
    root_dir = str(tmp_path / "stage2b_ring_root")
    os.makedirs(root_dir, exist_ok=True)

    torch.manual_seed(2027)
    # 16 tensors x 256 KiB = 4 MiB total (4x larger than the entire 1 MiB staging budget!)
    live_model = OrderedDict((f"layer_{i}.weight", torch.randn(256, 512, dtype=torch.bfloat16)) for i in range(16))
    live_optim = {
        "state": {
            i: {
                "exp_avg": torch.randn(256, 256, dtype=torch.float32),
                "step": torch.tensor(float(i + 1), dtype=torch.float32),
            }
            for i in range(4)
        },
        "param_groups": [{"lr": 1e-5}],
        "empty_tensor": torch.empty((0, 4), dtype=torch.bfloat16),
    }
    ep1_model_bytes = {k: _tensor_bytes(v) for k, v in live_model.items()}
    ep1_optim_bytes = {i: _tensor_bytes(live_optim["state"][i]["exp_avg"]) for i in range(4)}

    slot_bytes = 512 * 1024  # 512 KiB per ring slot
    max_pool_bytes = 2 * slot_bytes  # 1 MiB max staging budget (strictly < 4 MiB model + 1 MiB optim!)
    admission = NodeMemoryAdmissionController(
        initial_pool_bytes=slot_bytes,
        max_pool_bytes=max_pool_bytes,
        headroom_bytes=0,
        memory_probe_fn=lambda: (100 * 1024 * 1024, 1000 * 1024 * 1024),
    )
    borrow_reg = OffloadBorrowRegistry(allow_cow_fallback=False)

    ctx = mp.get_context("spawn")
    writer_entered = ctx.Event()
    writer_release = ctx.Event()
    writer = IsolatedSpawnWriter(
        admission=admission,
        nice_value=19,
        barrier_entered_event=writer_entered,
        barrier_release_event=writer_release,
        ring_slot_bytes=slot_bytes,
        enable_cuda_host_pin=False,
    )
    coord = CheckpointCoordinator(root_path=root_dir, run_id="s2b_ring", max_ckpt_to_keep=2)
    try:
        participants = [
            ParticipantPlan(
                role="actor",
                rank=0,
                world_size=1,
                backend="fsdp2_pt",
                saved_contents=("model", "optimizer"),
                required_files=(
                    "actor/model_world_size_1_rank_0.pt",
                    "actor/optim_world_size_1_rank_0.pt",
                ),
            )
        ]

        # Epoch 1 with paused writer: chunk 3 MUST backpressure until writer resumes!
        plan1, stg1 = coord.create_attempt(1, participants, artifact_kind="resumable_train")
        ep1_done = threading.Event()
        ep1_box: list = []

        def _submit_ep1():
            rec = writer.submit_epoch_artifacts_streaming(
                artifacts=[
                    ("persist_model", os.path.join(stg1, "actor", "model_world_size_1_rank_0.pt"), live_model),
                    ("persist_optimizer", os.path.join(stg1, "actor", "optim_world_size_1_rank_0.pt"), live_optim),
                ],
                local_path=os.path.join(stg1, "actor"),
                staging_root=stg1,
                run_id=plan1.run_id,
                attempt_id=plan1.attempt_id,
                global_step=1,
                role="actor",
                borrow_registry=borrow_reg,
            )
            ep1_box.append(rec)
            ep1_done.set()

        t1 = threading.Thread(target=_submit_ep1)
        t1.start()
        assert writer_entered.wait(timeout=15), "Spawn writer did not enter streaming chunk handler"
        assert not ep1_done.wait(timeout=0.05), "Multi-chunk stream failed to backpressure under 1 MiB budget!"
        assert admission.peak_reserved_bytes <= max_pool_bytes

        writer_release.set()
        assert ep1_done.wait(timeout=30), "Epoch 1 did not finish streaming after barrier release"
        t1.join(timeout=5)
        assert ep1_box[0].stage == SaveStage.SOURCE_FROZEN
        assert ep1_box[0].backpressure_ms > 0.0

        # Mutate ALL live tensors immediately after SOURCE_FROZEN!
        for k in live_model:
            live_model[k].mul_(-2.0).add_(3.0)
        for i in range(4):
            live_optim["state"][i]["exp_avg"].fill_(float(100 + i))
        ep2_model_bytes = {k: _tensor_bytes(v) for k, v in live_model.items()}
        ep2_optim_bytes = {i: _tensor_bytes(live_optim["state"][i]["exp_avg"]) for i in range(4)}

        recs1 = writer.wait([plan1.attempt_id], timeout_s=30)
        assert len(recs1) == 1 and recs1[0].stage == SaveStage.PERSISTED, recs1
        assert coord.record_receipt(recs1[0]) == SaveStage.COMMITTED

        slots_after_ep1 = writer.ring_slots_created
        assert 1 <= slots_after_ep1 <= 2
        assert writer.ring_peak_slot_bytes <= max_pool_bytes
        assert admission.peak_reserved_bytes <= max_pool_bytes
        assert writer.ring_chunks_streamed >= 10
        assert borrow_reg.borrow_count >= 20

        # Epoch 2: warm ring reuse MUST allocate 0 new slots!
        plan2, stg2 = coord.create_attempt(2, participants, artifact_kind="resumable_train")
        frozen2 = writer.submit_epoch_artifacts_streaming(
            artifacts=[
                ("persist_model", os.path.join(stg2, "actor", "model_world_size_1_rank_0.pt"), live_model),
                ("persist_optimizer", os.path.join(stg2, "actor", "optim_world_size_1_rank_0.pt"), live_optim),
            ],
            local_path=os.path.join(stg2, "actor"),
            staging_root=stg2,
            run_id=plan2.run_id,
            attempt_id=plan2.attempt_id,
            global_step=2,
            role="actor",
            borrow_registry=borrow_reg,
        )
        assert frozen2.stage == SaveStage.SOURCE_FROZEN
        recs2 = writer.wait([plan2.attempt_id], timeout_s=30)
        assert len(recs2) == 1 and recs2[0].stage == SaveStage.PERSISTED, recs2
        assert coord.record_receipt(recs2[0]) == SaveStage.COMMITTED
        assert writer.ring_slots_created == slots_after_ep1, "Epoch 2 failed to reuse warm memfd ring slots!"

        # Verify BOTH standard .pt files load cleanly via unmodified torch.load bit-exact!
        ep1_actor = os.path.join(root_dir, "global_step_1", "actor")
        ep2_actor = os.path.join(root_dir, "global_step_2", "actor")
        m1 = torch.load(os.path.join(ep1_actor, "model_world_size_1_rank_0.pt"), weights_only=False)
        o1 = torch.load(os.path.join(ep1_actor, "optim_world_size_1_rank_0.pt"), weights_only=False)
        m2 = torch.load(os.path.join(ep2_actor, "model_world_size_1_rank_0.pt"), weights_only=False)
        o2 = torch.load(os.path.join(ep2_actor, "optim_world_size_1_rank_0.pt"), weights_only=False)

        assert type(m1) is OrderedDict and type(m2) is OrderedDict
        for k, exp in ep1_model_bytes.items():
            assert _tensor_bytes(m1[k]) == exp
            assert _tensor_bytes(m2[k]) == ep2_model_bytes[k]
        for i, exp in ep1_optim_bytes.items():
            assert _tensor_bytes(o1["state"][i]["exp_avg"]) == exp
            assert _tensor_bytes(o2["state"][i]["exp_avg"]) == ep2_optim_bytes[i]
            assert float(o1["state"][i]["step"].item()) == float(i + 1)
        assert o1["empty_tensor"].shape == (0, 4) and o1["empty_tensor"].dtype == torch.bfloat16
        assert o1["param_groups"] == [{"lr": 1e-5}]
    finally:
        coord.close()
        writer.close()


def _gloo_streaming_dtensor_worker(port: int, work_dir: str, out_q: mp.Queue) -> None:
    try:
        from torch.distributed.tensor import DTensor, Shard

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        dist.init_process_group("gloo", rank=0, world_size=1)
        mesh = init_device_mesh("cpu", (1,))

        torch.manual_seed(77)
        locals_m = [torch.randn(128, 256, dtype=torch.bfloat16) for _ in range(6)]
        dt_model = OrderedDict((f"w_{i}", DTensor.from_local(t, mesh, [Shard(0)])) for i, t in enumerate(locals_m))
        expected_bytes = {f"w_{i}": _tensor_bytes(t) for i, t in enumerate(locals_m)}

        # Tight 128 KiB slot x 2 = 256 KiB budget for 384 KiB of DTensors!
        slot_bytes = 128 * 1024
        admission = NodeMemoryAdmissionController(
            initial_pool_bytes=slot_bytes,
            max_pool_bytes=2 * slot_bytes,
            headroom_bytes=0,
            memory_probe_fn=lambda: (50 * 1024 * 1024, 1000 * 1024 * 1024),
        )
        writer = IsolatedSpawnWriter(
            admission=admission,
            nice_value=19,
            ring_slot_bytes=slot_bytes,
            enable_cuda_host_pin=False,
        )
        coord = CheckpointCoordinator(root_path=work_dir, run_id="s2b_dtensor", max_ckpt_to_keep=2)
        try:
            participants = [
                ParticipantPlan(
                    role="actor",
                    rank=0,
                    world_size=1,
                    backend="fsdp2_pt",
                    saved_contents=("model",),
                    required_files=("actor/model_world_size_1_rank_0.pt",),
                )
            ]
            plan, stg = coord.create_attempt(1, participants, artifact_kind="resumable_train")
            frozen = writer.submit_epoch_artifacts_streaming(
                artifacts=[("persist_model", os.path.join(stg, "actor", "model_world_size_1_rank_0.pt"), dt_model)],
                local_path=os.path.join(stg, "actor"),
                staging_root=stg,
                run_id=plan.run_id,
                attempt_id=plan.attempt_id,
                global_step=1,
                role="actor",
            )
            assert frozen.stage == SaveStage.SOURCE_FROZEN
            # Mutate live DTensors immediately after SOURCE_FROZEN!
            for t in locals_m:
                t.zero_()
            recs = writer.wait([plan.attempt_id], timeout_s=30)
            assert len(recs) == 1 and recs[0].stage == SaveStage.PERSISTED, recs
            assert coord.record_receipt(recs[0]) == SaveStage.COMMITTED

            loaded = torch.load(
                os.path.join(work_dir, "global_step_1", "actor", "model_world_size_1_rank_0.pt"),
                weights_only=False,
            )
            assert type(loaded) is OrderedDict
            for k, exp in expected_bytes.items():
                assert isinstance(loaded[k], DTensor)
                assert _tensor_bytes(loaded[k]._local_tensor) == exp
                assert loaded[k]._spec.placements == dt_model[k]._spec.placements
            assert admission.peak_reserved_bytes <= 2 * slot_bytes
        finally:
            coord.close()
            writer.close()
        out_q.put({"ok": True})
    except BaseException as exc:  # noqa: BLE001
        import traceback

        out_q.put({"ok": False, "error": f"{exc}\n{traceback.format_exc()}"})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_stage2b_streaming_dtensor_roundtrip_without_writer_dist_init(tmp_path: Path):
    """Stage 2B gate: stream real DTensors through tight memfd ring & spawn writer with zero dist init in child."""
    work_dir = str(tmp_path / "stage2b_dtensor_root")
    os.makedirs(work_dir, exist_ok=True)
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_gloo_streaming_dtensor_worker, args=(_find_free_port(), work_dir, q))
    p.start()
    p.join(timeout=60)
    assert p.exitcode == 0
    res = q.get(timeout=10)
    assert res["ok"], res.get("error")
