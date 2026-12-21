# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""FSDP2 opt-in async checkpoint byte-exact fidelity and model_merger compatibility tests:
1. Real 2-GPU FSDP2 Live-Mutation Freeze Test:
   - Save sync reference at step T.
   - Start async save; pause background writer at deterministic barrier before disk I/O.
   - Immediately mutate live GPU FSDP2 parameters, optimizer state tensors, param_groups,
     lr_scheduler, RNG state, and dataloader state in place.
   - Release barrier, commit, then restore BOTH checkpoints in a brand-new 2-GPU process
     using unmodified FSDPCheckpointManager.load_checkpoint().
   - Verify 100% byte-exact equality (FQN, dtype, shape, DTensor spec, uint8 bit-pattern)
     across model, optimizer, scheduler, RNG, and dataloader, plus 1 real non-zero gradient
     optimizer.step() producing identical updated weights.
2. Real verl.model_merger HF export + AutoModelForCausalLM.from_pretrained weight verification.
3. CPU-offloaded tensor live-mutation test verifying explicit .clone() prevents CPU aliasing
   and max_in_flight_epochs=1 backpressure timing is recorded.
"""

import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from tokenizers import Tokenizer as HfCoreTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from verl.workers.engine.checkpoint_lifecycle import (
    CheckpointCoordinator,
    ParticipantPlan,
    SaveStage,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_file,
)
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_synthetic_tokenizer() -> PreTrainedTokenizerFast:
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


def _make_qwen_cfg() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        architectures=["Qwen2ForCausalLM"],
    )


def _tensor_bit_bytes(t: torch.Tensor) -> bytes:
    if isinstance(t, DTensor):
        t = t._local_tensor
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _compare_state_dicts_byte_exact(sd_a: dict, sd_b: dict, prefix: str = "") -> int:
    assert set(sd_a.keys()) == set(sd_b.keys()), f"Key mismatch at {prefix}: {set(sd_a) ^ set(sd_b)}"
    checked = 0
    for k in sorted(sd_a.keys(), key=str):
        va, vb = sd_a[k], sd_b[k]
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor), f"Type mismatch at {path}"
            assert va.dtype == vb.dtype, f"dtype mismatch at {path}: {va.dtype} vs {vb.dtype}"
            assert va.shape == vb.shape, f"shape mismatch at {path}: {va.shape} vs {vb.shape}"
            assert isinstance(va, DTensor) == isinstance(vb, DTensor), f"DTensor mismatch at {path}"
            if isinstance(va, DTensor):
                assert va.placements == vb.placements, f"placements mismatch at {path}"
                assert va.device_mesh.mesh_dim_names == vb.device_mesh.mesh_dim_names
            assert _tensor_bit_bytes(va) == _tensor_bit_bytes(vb), f"Bit-pattern mismatch at {path}"
            checked += 1
        elif isinstance(va, dict):
            assert isinstance(vb, dict), f"dict mismatch at {path}"
            checked += _compare_state_dicts_byte_exact(va, vb, prefix=path)
        elif isinstance(va, (list, tuple)):
            assert len(va) == len(vb), f"seq len mismatch at {path}"
            for i, (xa, xb) in enumerate(zip(va, vb, strict=True)):
                if isinstance(xa, dict):
                    checked += _compare_state_dicts_byte_exact(xa, xb, prefix=f"{path}[{i}]")
                elif isinstance(xa, torch.Tensor):
                    assert _tensor_bit_bytes(xa) == _tensor_bit_bytes(xb), f"Bit mismatch at {path}[{i}]"
                    checked += 1
                elif isinstance(xa, np.ndarray):
                    assert np.array_equal(xa, xb), f"ndarray mismatch at {path}[{i}]"
                    checked += 1
                elif isinstance(xa, (list, tuple)):
                    checked += _compare_state_dicts_byte_exact({"_": xa}, {"_": xb}, prefix=f"{path}[{i}]")
                else:
                    assert xa == xb, f"Value mismatch at {path}[{i}]: {xa} vs {xb}"
        elif isinstance(va, np.ndarray):
            assert np.array_equal(va, vb), f"ndarray mismatch at {path}"
            checked += 1
        else:
            assert va == vb, f"Scalar mismatch at {path}: {va} vs {vb}"
    return checked


def _fsdp2_save_worker(rank: int, world_size: int, port: int, work_dir: str, tokenizer_path: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        np.random.seed(2026)
        random.seed(2026)

        cfg = _make_qwen_cfg()
        base_model = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16, device="cuda")

        # Save full unsharded reference weights on rank 0 BEFORE wrapping so model_merger can check against them
        for layer in base_model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(base_model, mesh=mesh)

        opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)

        # Run 2 real non-zero training steps so optimizer momentum/variance buffers are populated
        torch.manual_seed(100 + rank)
        for _ in range(2):
            inp = torch.randint(0, 128, (2, 8), device="cuda")
            loss = base_model(input_ids=inp, labels=inp).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            sched.step()

        # Save full unsharded reference state dict at this exact training snapshot for model_merger check
        from verl.workers.engine.fsdp.utils.fsdp_utils import get_fsdp_full_state_dict

        full_ref = get_fsdp_full_state_dict(base_model, offload_to_cpu=True, rank0_only=True)
        if rank == 0:
            torch.save(full_ref, os.path.join(work_dir, "full_ref_weights.pt"))
        del full_ref

        tok = (
            AutoTokenizer.from_pretrained(tokenizer_path)
            if tokenizer_path and os.path.isdir(tokenizer_path)
            else _make_synthetic_tokenizer()
        )
        ckpt_cfg = OmegaConf.create(
            {"save_contents": ["model", "optimizer", "extra"], "load_contents": ["model", "optimizer", "extra"]}
        )
        mgr = FSDPCheckpointManager(
            model=base_model,
            optimizer=opt,
            lr_scheduler=sched,
            processing_class=tok,
            checkpoint_config=ckpt_cfg,
        )

        # Deterministic RNG state snapshot right before both sync_ref and async_save
        rng_snap = mgr.get_rng_state()

        # 1. Save independent synchronous reference checkpoint at this exact snapshot
        sync_root = os.path.join(work_dir, "sync_ref")
        sync_actor_dir = os.path.join(sync_root, "global_step_1", "actor")
        os.makedirs(sync_actor_dir, exist_ok=True)
        mgr.load_rng_state(rng_snap)
        sync_rec = mgr.save_checkpoint_coordinated(
            local_path=sync_actor_dir,
            staging_root=os.path.join(sync_root, "global_step_1"),
            run_id="sync_run",
            attempt_id="sync_1",
            global_step=1,
            role="actor",
        )
        assert sync_rec.stage == SaveStage.PERSISTED, sync_rec
        if rank == 0:
            torch.save({"cursor": 42, "epoch": 1}, os.path.join(sync_root, "global_step_1", "data.pt"))
        dist.barrier()

        # 2. Save async checkpoint with a deterministic barrier holding background thread BEFORE disk I/O
        async_root = os.path.join(work_dir, "async_run")
        coord = None
        plan = None
        staging_dir = None
        if rank == 0:
            coord = CheckpointCoordinator(async_root, run_id="async_run", max_ckpt_to_keep=2)
            participants = [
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
            ] + [
                ParticipantPlan(
                    role="driver",
                    rank=0,
                    world_size=1,
                    backend="driver_pt",
                    saved_contents=("dataloader",),
                    required_files=("data.pt",),
                    shared_file_owner=True,
                )
            ]
            plan, staging_dir = coord.create_attempt(1, participants)
            bcast = [plan.run_id, plan.attempt_id, staging_dir]
        else:
            bcast = [None, None, None]
        dist.broadcast_object_list(bcast, src=0)
        run_id, attempt_id, staging_dir = bcast
        async_actor_dir = os.path.join(staging_dir, "actor")

        writer_entered = threading.Event()
        release_writer = threading.Event()

        def _barrier_hook(_aid, _rk):
            writer_entered.set()
            assert release_writer.wait(timeout=30.0), "Timed out waiting for live-mutation release"

        mgr.load_rng_state(rng_snap)
        frozen_rec = mgr.save_checkpoint_async(
            local_path=async_actor_dir,
            staging_root=staging_dir,
            run_id=run_id,
            attempt_id=attempt_id,
            global_step=1,
            role="actor",
            write_barrier_hook=_barrier_hook,
        )
        assert frozen_rec.stage == SaveStage.SOURCE_FROZEN
        assert writer_entered.wait(timeout=15.0), "Background writer thread did not reach barrier"

        # 3. LIVE IN-PLACE MUTATION while background writer is STILL paused BEFORE writing to disk!
        with torch.no_grad():
            for p in base_model.parameters():
                if isinstance(p, DTensor):
                    p._local_tensor.add_(77.5)
                else:
                    p.add_(77.5)
            for state in opt.state.values():
                for sv in state.values():
                    if isinstance(sv, DTensor):
                        sv._local_tensor.add_(99.25)
                    elif isinstance(sv, torch.Tensor):
                        sv.add_(99.25)
            opt.param_groups[0]["lr"] = 0.999999
        sched.step()
        torch.manual_seed(999999)
        np.random.seed(999999)
        random.seed(999999)
        live_dl = {"cursor": 42, "epoch": 1}
        if rank == 0:
            data_path = os.path.join(staging_dir, "data.pt")
            torch.save(dict(live_dl), data_path)
            fsync_file(data_path)
            live_dl["cursor"] = 999999
            data_art = compute_file_artifact(data_path, staging_dir)

        # 4. Release background writer barrier and wait for persistence
        release_writer.set()
        persisted_list = mgr.wait_async_saves([attempt_id], timeout_s=60.0)
        assert len(persisted_list) == 1
        rec = persisted_list[0]
        assert rec.stage == SaveStage.PERSISTED, f"Rank {rank} failed: {rec}"

        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rec)
        if rank == 0:
            for r_rec in gathered:
                coord.record_receipt(r_rec)
            drv_rec = WorkerSaveReceipt(
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=1,
                role="driver",
                rank=0,
                world_size=1,
                storage_domain="local",
                stage=SaveStage.PERSISTED,
                files=(data_art,),
                persisted_ts_ns=time.monotonic_ns(),
            )
            stage = coord.record_receipt(drv_rec)
            assert stage == SaveStage.COMMITTED
            coord.close()
        mgr.close_async_writer()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _fsdp2_restore_and_verify_worker(rank: int, world_size: int, port: int, work_dir: str):
    """Brand-new 2-GPU process: restores sync_ref and async_run via unmodified load_checkpoint()."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))

        def _build_and_load(actor_dir: str):
            torch.manual_seed(777 + rank)
            cfg = _make_qwen_cfg()
            model = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16, device="cuda")
            for layer in model.model.layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(model, mesh=mesh)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
            ckpt_cfg = OmegaConf.create(
                {"save_contents": ["model", "optimizer", "extra"], "load_contents": ["model", "optimizer", "extra"]}
            )
            mgr = FSDPCheckpointManager(model=model, optimizer=opt, lr_scheduler=sched, checkpoint_config=ckpt_cfg)
            mgr.load_checkpoint(actor_dir)
            return model, opt, sched, mgr

        sync_actor = os.path.join(work_dir, "sync_ref", "global_step_1", "actor")
        async_actor = os.path.join(work_dir, "async_run", "global_step_1", "actor")

        # 1. Direct disk-level byte-exact comparison of rank-local saved .pt files
        n_model = _compare_state_dicts_byte_exact(
            torch.load(os.path.join(sync_actor, f"model_world_size_{world_size}_rank_{rank}.pt"), weights_only=False),
            torch.load(os.path.join(async_actor, f"model_world_size_{world_size}_rank_{rank}.pt"), weights_only=False),
            prefix=f"rank{rank}.model_pt",
        )
        n_optim = _compare_state_dicts_byte_exact(
            torch.load(os.path.join(sync_actor, f"optim_world_size_{world_size}_rank_{rank}.pt"), weights_only=False),
            torch.load(os.path.join(async_actor, f"optim_world_size_{world_size}_rank_{rank}.pt"), weights_only=False),
            prefix=f"rank{rank}.optim_pt",
        )
        n_extra = _compare_state_dicts_byte_exact(
            torch.load(
                os.path.join(sync_actor, f"extra_state_world_size_{world_size}_rank_{rank}.pt"), weights_only=False
            ),
            torch.load(
                os.path.join(async_actor, f"extra_state_world_size_{world_size}_rank_{rank}.pt"), weights_only=False
            ),
            prefix=f"rank{rank}.extra_pt",
        )
        if rank == 0:
            assert torch.load(
                os.path.join(work_dir, "sync_ref", "global_step_1", "data.pt"), weights_only=False
            ) == torch.load(os.path.join(work_dir, "async_run", "global_step_1", "data.pt"), weights_only=False)

        # 2. Load via unmodified FSDPCheckpointManager.load_checkpoint() and run 1 real non-zero grad step!
        m_sync, o_sync, s_sync, _ = _build_and_load(sync_actor)
        m_async, o_async, s_async, _ = _build_and_load(async_actor)

        _compare_state_dicts_byte_exact(m_sync.state_dict(), m_async.state_dict(), prefix=f"rank{rank}.loaded_model")
        assert o_sync.state_dict()["param_groups"] == o_async.state_dict()["param_groups"]
        assert s_sync.state_dict() == s_async.state_dict()

        # Deterministic identical batch -> 1 real non-zero gradient update on both restored models
        torch.manual_seed(555 + rank)
        batch = torch.randint(0, 128, (2, 8), device="cuda")

        loss_s = m_sync(input_ids=batch, labels=batch).loss
        loss_s.backward()
        grad_norm_s = sum(
            (p.grad._local_tensor if isinstance(p.grad, DTensor) else p.grad).float().norm().item()
            for p in m_sync.parameters()
            if p.grad is not None
        )
        o_sync.step()
        o_sync.zero_grad()

        loss_a = m_async(input_ids=batch, labels=batch).loss
        loss_a.backward()
        grad_norm_a = sum(
            (p.grad._local_tensor if isinstance(p.grad, DTensor) else p.grad).float().norm().item()
            for p in m_async.parameters()
            if p.grad is not None
        )
        o_async.step()
        o_async.zero_grad()

        assert grad_norm_s > 0.0 and grad_norm_a > 0.0
        assert abs(loss_s.item() - loss_a.item()) == 0.0, f"Loss mismatch: {loss_s.item()} vs {loss_a.item()}"
        _compare_state_dicts_byte_exact(m_sync.state_dict(), m_async.state_dict(), prefix=f"rank{rank}.post_step")

        if rank == 0:
            report = {
                "checked_model_tensors": n_model,
                "checked_optim_entries": n_optim,
                "checked_extra_entries": n_extra,
                "post_restore_loss": loss_a.item(),
                "post_restore_grad_norm": grad_norm_a,
            }
            with open(os.path.join(work_dir, "fidelity_report.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs for 2-rank FSDP2 fidelity test")
def test_fsdp2_live_mutation_byte_exact_and_model_merger(tmp_path):
    work_dir = str(tmp_path)
    tokenizer_path = os.environ.get("VERL_TEST_TOKENIZER_PATH", "")

    # Process group 1: save sync_ref + live-mutated async_run
    port1 = _find_free_port()
    mp.spawn(_fsdp2_save_worker, args=(2, port1, work_dir, tokenizer_path), nprocs=2, join=True)

    # Process group 2 (completely clean processes): restore both via unmodified load_checkpoint + 1 grad step
    port2 = _find_free_port()
    mp.spawn(_fsdp2_restore_and_verify_worker, args=(2, port2, work_dir), nprocs=2, join=True)

    with open(os.path.join(work_dir, "fidelity_report.json"), encoding="utf-8") as f:
        report = json.load(f)
    assert report["checked_model_tensors"] > 0
    assert report["checked_optim_entries"] > 0
    assert report["post_restore_grad_norm"] > 0.0

    # 3. Verify unmodified verl.model_merger exports async FSDP2 checkpoint -> AutoModelForCausalLM.from_pretrained
    merged_dir = os.path.join(work_dir, "merged_hf")
    async_actor_dir = os.path.join(work_dir, "async_run", "global_step_1", "actor")
    cmd = [
        sys.executable,
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        "fsdp",
        "--local_dir",
        async_actor_dir,
        "--target_dir",
        merged_dir,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"model_merger failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    merged_model = AutoModelForCausalLM.from_pretrained(merged_dir, torch_dtype=torch.bfloat16)
    ref_sd = torch.load(os.path.join(work_dir, "full_ref_weights.pt"), map_location="cpu", weights_only=False)
    merged_sd = merged_model.state_dict()
    assert set(ref_sd.keys()) == set(merged_sd.keys())
    for k in sorted(ref_sd.keys()):
        assert _tensor_bit_bytes(ref_sd[k]) == _tensor_bit_bytes(merged_sd[k]), f"Merged HF weight mismatch at {k}"


def test_cpu_offloaded_live_mutation_no_aliasing_and_backpressure(tmp_path):
    """Verify CPU-resident tensors are explicitly cloned (not aliased) and backpressure is recorded."""
    cfg = _make_qwen_cfg()
    model = Qwen2ForCausalLM(cfg)  # CPU-resident tensors
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inp = torch.randint(0, 128, (2, 4))
    model(input_ids=inp, labels=inp).loss.backward()
    opt.step()
    opt.zero_grad()

    ref_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ckpt_cfg = OmegaConf.create({"save_contents": ["model", "optimizer", "extra"]})
    with patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.get_world_size", return_value=1):
        mgr = FSDPCheckpointManager(model=model, optimizer=opt, checkpoint_config=ckpt_cfg)

    entered = threading.Event()
    release = threading.Event()

    def _hook(_aid, _rk):
        entered.set()
        assert release.wait(timeout=15.0)

    try:
        stg1 = str(tmp_path / "stg1")
        rec1 = mgr.save_checkpoint_async(
            local_path=os.path.join(stg1, "actor"),
            staging_root=stg1,
            run_id="cpu_run",
            attempt_id="step_1_cpu",
            global_step=1,
            role="actor",
            max_in_flight_epochs=1,
            write_barrier_hook=_hook,
        )
        assert rec1.stage == SaveStage.SOURCE_FROZEN
        assert entered.wait(timeout=10.0)

        # Mutate CPU tensors in-place immediately after SOURCE_FROZEN!
        with torch.no_grad():
            for p in model.parameters():
                p.add_(42.0)

        # Trigger attempt 2 in another thread to prove max_in_flight_epochs=1 blocks until attempt 1 finishes
        bp_holder = {}

        def _submit_second():
            stg2 = str(tmp_path / "stg2")
            bp_holder["rec2"] = mgr.save_checkpoint_async(
                local_path=os.path.join(stg2, "actor"),
                staging_root=stg2,
                run_id="cpu_run",
                attempt_id="step_2_cpu",
                global_step=2,
                role="actor",
                max_in_flight_epochs=1,
            )

        t2 = threading.Thread(target=_submit_second)
        t2.start()
        time.sleep(0.15)
        assert t2.is_alive(), "Second async save should wait under max_in_flight_epochs=1 backpressure"
        release.set()
        t2.join(timeout=15.0)
        assert not t2.is_alive()
        assert bp_holder["rec2"].backpressure_ms >= 50.0

        done = mgr.wait_async_saves(["step_1_cpu", "step_2_cpu"], timeout_s=30.0)
        assert all(r.stage == SaveStage.PERSISTED for r in done)

        saved1 = torch.load(os.path.join(stg1, "actor", "model_world_size_1_rank_0.pt"), weights_only=False)
        _compare_state_dicts_byte_exact(ref_weights, saved1, prefix="cpu_no_alias")
    finally:
        mgr.close_async_writer()
