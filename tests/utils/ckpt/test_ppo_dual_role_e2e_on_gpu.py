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

"""End-to-end multi-GPU Dual-Role PPO (Actor + Critic) coordinated checkpoint & clean resume gate.

Verifies the complete PR #1 / PR #2 dual-role PPO lifecycle on real colocated Ray FSDP2 workers
using PyTorch SDPA (no flash_attn required):
  - Colocated Actor (CausalLM + ppo_loss) and Critic (TokenClassification value_model + value_loss)
    on real CUDA GPUs via ``create_colocated_worker_cls`` and ``RayWorkerGroup``;
  - Asymmetric retention rejection (``max_actor_ckpt_to_keep != max_critic_ckpt_to_keep``);
  - Symmetric ``keep=1`` coordinated async checkpointing via ``TrainerCheckpointCoordinator`` across
    Actor + Critic + Driver (``data.pt``) with live PPO mutation overlap during background persistence;
  - Atomic ``COMMIT.json`` publication, ``.trash/`` retirement of superseded generations, zero
    ``.staging/`` remnants, and clean ``drain()``;
  - Brand-new Ray cluster resume via ``find_latest_ckpt_path()`` restoring BOTH Actor and Critic
    weights + AdamW optimizer state, verified by exact probe-batch ``log_probs`` & ``values`` match,
    followed by continued real PPO Actor + Critic training steps and ``verl.model_merger`` export.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import ray
import torch
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForTokenClassification, AutoTokenizer

from verl.single_controller.ray import (
    RayClassWithInitArgs,
    RayResourcePool,
    RayWorkerGroup,
    create_colocated_worker_cls,
)
from verl.utils.misc.fs import find_latest_ckpt_path
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.model import compute_position_id_with_mask
from verl.utils.tensor.padding import left_right_2_no_padding, no_padding_2_padding
from verl.workers.config import (
    ActorConfig,
    CheckpointConfig,
    CriticConfig,
    FSDPEngineConfig,
    FSDPOptimizerConfig,
    HFModelConfig,
)
from verl.workers.engine.checkpoint_lifecycle import TrainerCheckpointCoordinator
from verl.workers.engine_workers import TrainingWorker, TrainingWorkerConfig
from verl.workers.utils.losses import ppo_loss, value_loss

DEFAULT_MODEL_PATH = os.environ.get("VERL_DUAL_ROLE_PPO_MODEL", "")


def _create_tiny_actor_model_dir(output_dir: str) -> str:
    """Create a self-contained tiny Qwen2 causal LM + tokenizer for CI without external weights."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for i in range(3, 256):
        vocab[f"tok{i}"] = i
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        architectures=["Qwen2ForCausalLM"],
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg).to(torch.bfloat16)
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def _create_value_model_dir(language_model_path: str, output_dir: str) -> str:
    """Create a real TokenClassification value model initialized deterministically for Critic."""
    torch.manual_seed(1234)
    cfg = AutoConfig.from_pretrained(language_model_path)
    cfg.num_labels = 1
    cfg.classifier_dropout = 0.0
    cfg.tie_word_embeddings = False
    model = AutoModelForTokenClassification.from_config(cfg)
    model.to(torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(language_model_path)
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    cfg.save_pretrained(output_dir)
    return output_dir


def _build_worker_cfg(
    *,
    model_type: str,
    model_path: str,
    world_size: int,
    use_spawn_writer: bool,
) -> TrainingWorkerConfig:
    model_cfg = HFModelConfig(
        path=model_path,
        use_remove_padding=True,
        use_fused_kernels=False,
        override_config={"attn_implementation": "sdpa"},
    )
    engine_cfg = FSDPEngineConfig(
        forward_only=False,
        fsdp_size=world_size,
        strategy="fsdp2",
        ulysses_sequence_parallel_size=1,
        param_offload=False,
        optimizer_offload=False,
        use_dynamic_bsz=True,
        use_remove_padding=True,
        max_token_len_per_gpu=512,
        infer_max_token_len_per_gpu=512,
    )
    optim_cfg = FSDPOptimizerConfig(lr=1e-5 if model_type == "value_model" else 1e-6)
    ckpt_cfg = CheckpointConfig(
        save_contents=["model", "optimizer", "extra"],
        load_contents=["model", "optimizer", "extra"],
        async_save=True,
        coordinated_commit=True,
        async_error_policy="fail_fast",
        max_in_flight_epochs=1,
        drain_timeout_s=120.0,
        use_spawn_writer=use_spawn_writer,
        staging_budget_mb=2048 if use_spawn_writer else None,
        writer_nice=19,
        use_offload_borrow=use_spawn_writer,
        streaming_chunk_mb=256,
        enable_cuda_host_pin=True,
    )
    return TrainingWorkerConfig(
        model_type=model_type,
        model_config=model_cfg,
        engine_config=engine_cfg,
        optimizer_config=optim_cfg,
        checkpoint_config=ckpt_cfg,
    )


def _make_ppo_batch(vocab_size: int, seed: int, batch_size: int = 8, seqlen: int = 32) -> dict:
    rng = torch.Generator().manual_seed(seed)
    response_length = seqlen // 2
    input_ids = torch.randint(10, min(vocab_size, 32000), (batch_size, seqlen), generator=rng)
    attention_mask = torch.ones((batch_size, seqlen), dtype=torch.long)
    position_ids = compute_position_id_with_mask(attention_mask)
    responses = input_ids[:, response_length:]
    response_mask = attention_mask[:, response_length:]
    global_token_num = torch.sum(attention_mask, dim=-1).tolist()
    return {
        "tensors": {
            "input_ids": input_ids.contiguous(),
            "prompts": input_ids[:, :response_length].contiguous(),
            "attention_mask": attention_mask.contiguous(),
            "position_ids": position_ids.contiguous(),
            "responses": responses.contiguous(),
            "response_mask": response_mask.contiguous(),
        },
        "non_tensors": {
            "temperature": 1.0,
            "global_token_num": global_token_num,
            "compute_loss": False,
        },
    }


def _eval_dual_role(actor_wg, critic_wg, data: dict) -> tuple[torch.Tensor, torch.Tensor]:
    td = left_right_2_no_padding(tu.get_tensordict(dict(data["tensors"]), dict(data["non_tensors"])))
    actor_out = actor_wg.infer_batch(td).get()
    log_probs = no_padding_2_padding(tu.get(actor_out, "log_probs").float().cpu(), td)

    critic_out = critic_wg.infer_batch(td).get()
    values = no_padding_2_padding(tu.get(critic_out, "values").float().cpu(), td)
    return log_probs, values


def _step_dual_role_ppo(actor_wg, critic_wg, data: dict, seed: int) -> tuple[dict, dict]:
    log_probs, values = _eval_dual_role(actor_wg, critic_wg, data)
    rng = torch.Generator().manual_seed(seed + 999)
    responses = data["tensors"]["responses"]
    rewards = torch.randn(responses.shape, dtype=torch.float32, generator=rng)
    returns = values + rewards
    advantages = rewards - rewards.mean()

    critic_tensors = {**data["tensors"], "values": values, "returns": returns}
    critic_td = left_right_2_no_padding(tu.get_tensordict(critic_tensors, dict(data["non_tensors"])))
    tu.assign_non_tensor(critic_td, global_batch_size=critic_td.shape[0], disable_auto_offload=True)
    critic_res = critic_wg.train_batch(critic_td).get()
    critic_metrics = tu.get(critic_res, "metrics")

    actor_tensors = {
        **data["tensors"],
        "old_log_probs": log_probs,
        "advantages": advantages,
        "ref_log_prob": log_probs.clone(),
    }
    actor_td = left_right_2_no_padding(tu.get_tensordict(actor_tensors, dict(data["non_tensors"])))
    tu.assign_non_tensor(actor_td, global_batch_size=actor_td.shape[0], disable_auto_offload=True)
    actor_res = actor_wg.train_batch(actor_td).get()
    actor_metrics = tu.get(actor_res, "metrics")
    return actor_metrics, critic_metrics


def _extract_scalar_metrics(raw_metrics: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in raw_metrics.items():
        items = v if isinstance(v, (list, tuple)) else [v]
        nums: list[float] = []
        for item in items:
            val = getattr(item, "value", item)
            if isinstance(val, torch.Tensor):
                if val.numel() == 1:
                    nums.append(float(val.detach().item()))
            elif isinstance(val, (int, float, np.number)):
                nums.append(float(val))
        if nums:
            out[k] = round(float(np.mean(nums)), 6)
    return out


class _FakeStatefulDataloader:
    def __init__(self, step: int = 0):
        self.step = step

    def state_dict(self) -> dict:
        return {"cursor_step": self.step, "epoch": 0}

    def load_state_dict(self, sd: dict) -> None:
        self.step = int(sd["cursor_step"])


def _build_coordinator_harness(
    *,
    actor_wg,
    critic_wg,
    ckpt_dir: str,
    max_actor_keep: int,
    max_critic_keep: int,
    use_spawn_writer: bool,
) -> SimpleNamespace:
    cfg = OmegaConf.create(
        {
            "trainer": {
                "default_local_dir": ckpt_dir,
                "default_hdfs_dir": None,
                "max_actor_ckpt_to_keep": max_actor_keep,
                "max_critic_ckpt_to_keep": max_critic_keep,
            },
            "actor_rollout_ref": {
                "actor": {
                    "strategy": "fsdp2",
                    "checkpoint": {
                        "save_contents": ["model", "optimizer", "extra"],
                        "load_contents": ["model", "optimizer", "extra"],
                        "async_save": True,
                        "coordinated_commit": True,
                        "async_error_policy": "fail_fast",
                        "max_in_flight_epochs": 1,
                        "drain_timeout_s": 120.0,
                        "use_spawn_writer": use_spawn_writer,
                    },
                }
            },
            "critic": {
                "strategy": "fsdp2",
                "checkpoint": {
                    "save_contents": ["model", "optimizer", "extra"],
                    "load_contents": ["model", "optimizer", "extra"],
                    "async_save": True,
                    "coordinated_commit": True,
                    "async_error_policy": "fail_fast",
                    "max_in_flight_epochs": 1,
                    "drain_timeout_s": 120.0,
                    "use_spawn_writer": use_spawn_writer,
                },
            },
        }
    )
    return SimpleNamespace(
        config=cfg,
        use_critic=True,
        actor_rollout_wg=actor_wg,
        critic_wg=critic_wg,
        train_dataloader=_FakeStatefulDataloader(0),
        global_steps=0,
        checkpoint_callback=None,
    )


def _spawn_colocated_dual_role_wgs(
    *,
    actor_model_path: str,
    critic_model_path: str,
    world_size: int,
    use_spawn_writer: bool,
):
    actor_wcfg = _build_worker_cfg(
        model_type="language_model",
        model_path=actor_model_path,
        world_size=world_size,
        use_spawn_writer=use_spawn_writer,
    )
    critic_wcfg = _build_worker_cfg(
        model_type="value_model",
        model_path=critic_model_path,
        world_size=world_size,
        use_spawn_writer=use_spawn_writer,
    )
    pool = RayResourcePool(process_on_nodes=[world_size], use_gpu=True)
    class_dict = {
        "actor": RayClassWithInitArgs(cls=ray.remote(TrainingWorker), config=actor_wcfg),
        "critic": RayClassWithInitArgs(cls=ray.remote(TrainingWorker), config=critic_wcfg),
    }
    colocated_cls = create_colocated_worker_cls(class_dict=class_dict)
    wg_dict = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=colocated_cls, device_name="cuda")
    wgs = wg_dict.spawn(prefix_set=["actor", "critic"])
    actor_wg = wgs["actor"]
    critic_wg = wgs["critic"]

    actor_wg.reset()
    critic_wg.reset()

    actor_algo_cfg = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=-1)
    actor_wg.set_loss_fn(partial(ppo_loss, config=actor_algo_cfg))

    critic_algo_cfg = CriticConfig(
        strategy="fsdp2",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=-1,
        model=critic_wcfg.model_config,
    )
    critic_wg.set_loss_fn(partial(value_loss, config=critic_algo_cfg))
    return actor_wg, critic_wg, actor_wcfg.model_config.hf_config.vocab_size


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs")
@pytest.mark.parametrize("use_spawn_writer", [False, True], ids=["pr1_thread", "pr2_spawn_pinned"])
def test_dual_role_ppo_sdpa_symmetric_keep1_atomic_commit_and_clean_resume(tmp_path: Path, use_spawn_writer: bool):
    """Full 2/4-GPU colocated Actor+Critic PPO E2E with SDPA, symmetric keep=1, COMMIT.json, and clean resume."""
    actor_model_dir = DEFAULT_MODEL_PATH
    if not actor_model_dir or not os.path.isdir(actor_model_dir):
        actor_model_dir = _create_tiny_actor_model_dir(str(tmp_path / f"tiny_actor_spawn{int(use_spawn_writer)}"))

    world_size = min(torch.cuda.device_count(), int(os.environ.get("VERL_DUAL_ROLE_PPO_GPUS", "2")))
    ckpt_dir = str(tmp_path / f"dual_role_ppo_ws{world_size}_spawn{int(use_spawn_writer)}")
    critic_model_dir = str(tmp_path / f"critic_val_model_spawn{int(use_spawn_writer)}")
    _create_value_model_dir(actor_model_dir, critic_model_dir)
    ray_tmp = f"/tmp/ray_ppo_e2e_{os.getpid()}_{int(use_spawn_writer)}"
    shutil.rmtree(ray_tmp, ignore_errors=True)

    probe_batch: dict
    step4_log_probs: torch.Tensor
    step4_values: torch.Tensor
    telemetry: dict = {
        "world_size": world_size,
        "use_spawn_writer": use_spawn_writer,
        "attn_implementation": "sdpa",
    }

    # ========================= PHASE 1: TRAIN STEPS 1..4 & ATOMIC COMMIT =========================
    t_p1 = time.perf_counter()
    ray.init(_temp_dir=ray_tmp, ignore_reinit_error=True, log_to_driver=True)
    try:
        actor_wg, critic_wg, vocab_size = _spawn_colocated_dual_role_wgs(
            actor_model_path=actor_model_dir,
            critic_model_path=critic_model_dir,
            world_size=world_size,
            use_spawn_writer=use_spawn_writer,
        )

        # Gate 1: asymmetric retention MUST fail fast in coordinated dual-role mode
        bad_trainer = _build_coordinator_harness(
            actor_wg=actor_wg,
            critic_wg=critic_wg,
            ckpt_dir=ckpt_dir,
            max_actor_keep=2,
            max_critic_keep=1,
            use_spawn_writer=use_spawn_writer,
        )
        with pytest.raises(ValueError, match="max_actor_ckpt_to_keep"):
            TrainerCheckpointCoordinator(bad_trainer).ensure()

        trainer = _build_coordinator_harness(
            actor_wg=actor_wg,
            critic_wg=critic_wg,
            ckpt_dir=ckpt_dir,
            max_actor_keep=1,
            max_critic_keep=1,
            use_spawn_writer=use_spawn_writer,
        )
        coord = TrainerCheckpointCoordinator(trainer)
        probe_batch = _make_ppo_batch(vocab_size, seed=7777, batch_size=world_size * 2, seqlen=32)

        for step in range(1, 5):
            batch = _make_ppo_batch(vocab_size, seed=100 + step, batch_size=world_size * 2, seqlen=32)
            actor_m, critic_m = _step_dual_role_ppo(actor_wg, critic_wg, batch, seed=100 + step)
            trainer.global_steps = step
            trainer.train_dataloader.step = step
            if step in (2, 4):
                t_save0 = time.perf_counter()
                coord.save_checkpoint(critic_role="critic")
                telemetry[f"step{step}_fg_save_ms"] = round((time.perf_counter() - t_save0) * 1000.0, 2)
            else:
                coord.poll()
            if step == 4:
                step4_log_probs, step4_values = _eval_dual_role(actor_wg, critic_wg, probe_batch)
                telemetry["step4_actor_metrics"] = _extract_scalar_metrics(actor_m)
                telemetry["step4_critic_metrics"] = _extract_scalar_metrics(critic_m)

        coord.drain(timeout_s=120.0, on_exception=False)
    finally:
        ray.shutdown()
        shutil.rmtree(ray_tmp, ignore_errors=True)
    telemetry["phase1_wall_s"] = round(time.perf_counter() - t_p1, 2)

    # Verify Phase 1 disk invariants: ONLY global_step_4 remains, COMMIT.json has actor+critic+driver SHA-256
    step_dirs = sorted(d for d in os.listdir(ckpt_dir) if d.startswith("global_step_"))
    assert step_dirs == ["global_step_4"], f"Symmetric keep=1 failed: {step_dirs}"
    staging_remnants = os.listdir(os.path.join(ckpt_dir, ".staging"))
    assert staging_remnants == [], f"Unexpected staging remnants: {staging_remnants}"
    assert Path(ckpt_dir, "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip() == "4"
    manifest4 = json.loads(Path(ckpt_dir, "global_step_4", "COMMIT.json").read_text(encoding="utf-8"))
    assert manifest4["global_step"] == 4
    roles4 = {p["role"] for p in manifest4["participants"]}
    assert roles4 == {"actor", "critic", "driver"}, roles4
    rel_files4 = [f["relpath"] for f in manifest4["artifacts"]]
    for r in range(world_size):
        assert f"actor/model_world_size_{world_size}_rank_{r}.pt" in rel_files4
        assert f"actor/optim_world_size_{world_size}_rank_{r}.pt" in rel_files4
        assert f"critic/model_world_size_{world_size}_rank_{r}.pt" in rel_files4
        assert f"critic/optim_world_size_{world_size}_rank_{r}.pt" in rel_files4
    assert "data.pt" in rel_files4
    assert all(f.get("checksum_algo") == "sha256" and f.get("checksum_hex") for f in manifest4["artifacts"])

    # ========================= PHASE 2: CLEAN RAY RESUME -> STEPS 5..6 =========================
    t_p2 = time.perf_counter()
    ray.init(_temp_dir=ray_tmp, ignore_reinit_error=True, log_to_driver=True)
    try:
        latest_dir = find_latest_ckpt_path(ckpt_dir)
        assert latest_dir is not None and latest_dir.endswith("global_step_4"), latest_dir

        actor_wg2, critic_wg2, vocab_size2 = _spawn_colocated_dual_role_wgs(
            actor_model_path=actor_model_dir,
            critic_model_path=critic_model_dir,
            world_size=world_size,
            use_spawn_writer=use_spawn_writer,
        )
        # Restore BOTH Actor and Critic + dataloader from global_step_4!
        actor_wg2.load_checkpoint(os.path.join(latest_dir, "actor"))
        critic_wg2.load_checkpoint(os.path.join(latest_dir, "critic"))
        restored_dl = _FakeStatefulDataloader(0)
        restored_dl.load_state_dict(torch.load(os.path.join(latest_dir, "data.pt"), weights_only=False))
        assert restored_dl.step == 4

        # Exact bit-level numerical equivalence check on BOTH restored Actor and restored Critic!
        resumed_log_probs, resumed_values = _eval_dual_role(actor_wg2, critic_wg2, probe_batch)
        actor_max_diff = float((resumed_log_probs - step4_log_probs).abs().max().item())
        critic_max_diff = float((resumed_values - step4_values).abs().max().item())
        telemetry["resume_actor_logprob_max_abs_diff"] = actor_max_diff
        telemetry["resume_critic_value_max_abs_diff"] = critic_max_diff
        assert actor_max_diff == 0.0, f"Actor resume drift: {actor_max_diff}"
        assert critic_max_diff == 0.0, f"Critic resume drift: {critic_max_diff}"

        trainer2 = _build_coordinator_harness(
            actor_wg=actor_wg2,
            critic_wg=critic_wg2,
            ckpt_dir=ckpt_dir,
            max_actor_keep=1,
            max_critic_keep=1,
            use_spawn_writer=use_spawn_writer,
        )
        trainer2.train_dataloader = restored_dl
        trainer2.global_steps = 4
        coord2 = TrainerCheckpointCoordinator(trainer2)

        for step in (5, 6):
            batch = _make_ppo_batch(vocab_size2, seed=100 + step, batch_size=world_size * 2, seqlen=32)
            _step_dual_role_ppo(actor_wg2, critic_wg2, batch, seed=100 + step)
            trainer2.global_steps = step
            trainer2.train_dataloader.step = step
            if step == 6:
                t_save6 = time.perf_counter()
                coord2.save_checkpoint(critic_role="critic")
                telemetry["step6_fg_save_ms"] = round((time.perf_counter() - t_save6) * 1000.0, 2)
            else:
                coord2.poll()

        # Verify step 6 weights genuinely moved after resumed PPO training
        step6_log_probs, step6_values = _eval_dual_role(actor_wg2, critic_wg2, probe_batch)
        assert float((step6_values - step4_values).abs().max().item()) > 0.0
        assert float((step6_log_probs - step4_log_probs).abs().max().item()) > 0.0

        coord2.drain(timeout_s=120.0, on_exception=False)
    finally:
        ray.shutdown()
        shutil.rmtree(ray_tmp, ignore_errors=True)
    telemetry["phase2_resume_wall_s"] = round(time.perf_counter() - t_p2, 2)

    step_dirs2 = sorted(d for d in os.listdir(ckpt_dir) if d.startswith("global_step_"))
    assert step_dirs2 == ["global_step_6"], f"Symmetric keep=1 after resume failed: {step_dirs2}"
    assert Path(ckpt_dir, "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip() == "6"
    manifest6 = json.loads(Path(ckpt_dir, "global_step_6", "COMMIT.json").read_text(encoding="utf-8"))
    assert manifest6["global_step"] == 6 and {p["role"] for p in manifest6["participants"]} == {
        "actor",
        "critic",
        "driver",
    }

    # Verify unmodified verl.model_merger exports resumed Actor checkpoint cleanly
    merged_dir = str(tmp_path / f"merged_actor_spawn{int(use_spawn_writer)}")
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "verl.model_merger",
            "merge",
            "--backend",
            "fsdp",
            "--local_dir",
            os.path.join(ckpt_dir, "global_step_6", "actor"),
            "--target_dir",
            merged_dir,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"model_merger failed:\n{res.stdout}\n{res.stderr}"
    _ = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.bfloat16)
    telemetry["model_merger_ok"] = True

    out_path = os.environ.get("VERL_DUAL_ROLE_PPO_RESULT_JSON")
    if out_path:
        existing = json.loads(Path(out_path).read_text(encoding="utf-8")) if os.path.isfile(out_path) else {}
        existing["pr2_spawn_pinned" if use_spawn_writer else "pr1_thread"] = telemetry
        Path(out_path).write_text(json.dumps(existing, indent=2), encoding="utf-8")
