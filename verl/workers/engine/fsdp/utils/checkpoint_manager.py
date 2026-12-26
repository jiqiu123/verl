# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import copy
import ctypes
import gc
import json
import logging
import os
import threading
import time
import traceback
import warnings
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Callable, Generator, Iterator, Optional

import torch
import torch.distributed
from omegaconf import DictConfig
from safetensors.torch import save_file
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.fsdp._common_utils import clean_tensor_name
from transformers import PreTrainedTokenizer, ProcessorMixin
from transformers.dynamic_module_utils import custom_object_save

from verl.utils.distributed.device import get_torch_device, is_device_available
from verl.utils.logger import log_with_rank
from verl.utils.misc.fs import copy_to_local, is_non_local, local_mkdir_safe
from verl.utils.tensor.model import convert_weight_keys, copy_generation_config
from verl.workers.engine.checkpoint_lifecycle import (
    FileArtifactEntry,
    SaveStage,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_dir,
    fsync_file,
)
from verl.workers.engine.checkpoint_manager import BaseCheckpointManager
from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp_version, get_fsdp_state_ctx, normalize_peft_param_name

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover
    DTensor = None  # type: ignore[assignment]

_LIBC_MALLOC_TRIM: Optional[Callable[[int], int]] = None
try:
    _libc = ctypes.CDLL("libc.so.6")
    _trim_fn = getattr(_libc, "malloc_trim", None)
    if _trim_fn is not None:
        _trim_fn.argtypes = [ctypes.c_size_t]
        _trim_fn.restype = ctypes.c_int
        _LIBC_MALLOC_TRIM = _trim_fn
except OSError:
    _LIBC_MALLOC_TRIM = None


def _trim_host_heap() -> None:
    """Return freed multi-MB snapshot buffers to the OS on glibc platforms to prevent RSS creep."""
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


# Setup logging
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@contextmanager
def sync_checkpoint_errors(stage: str):
    """Propagate local I/O errors after all ranks finish the same collective operations."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    message = f"{type(error).__name__}: {error}" if error is not None else None
    errors = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(errors, message)
    if any(errors):
        raise RuntimeError(f"{stage} failed: {errors}") from error


@dataclass
class FSDPConfig:
    """Configuration for FSDP checkpointing.

    Args:
        FSDP_version (int): Version of FSDP being used.
        world_size (int): Number of processes in the distributed training setup.
    """

    FSDP_version: int
    world_size: int


class FSDPCheckpointManager(BaseCheckpointManager):
    """
    Manage FSDP checkpointing in SPMD training.

    - Saves/loads per-rank sharded model & optimizer states
    - Persists full lr_scheduler and RNG state
    - Stores HF tokenizer/processor and model/config for unified restore

    Args:
        model (FSDP): Wrapped model instance.
        optimizer (Optimizer): Training optimizer.
        lr_scheduler (LRScheduler): Learning-rate scheduler.
        processing_class (PreTrainedTokenizer or ProcessorMixin, optional):
            Pre-/post-processing artifact handler.
        checkpoint_contents DictConfig: Configuration for checkpoint contents.
            - 'load': Components to load; must contain 'model'. Defaults to ['model', 'optimizer', 'extra'].
            - 'save': Components to save; must contain 'model'. Defaults to ['model', 'optimizer', 'extra'].
        trust_remote_code: Whether to trust_remote_code when loading the model configuration
        per_tensor_param_fn: Callable with the engine ``get_per_tensor_param`` contract yielding the full
            HF-format weights streamed into the 'hf_model' export; required when 'hf_model' is saved. It is called
            collectively on every rank.
        hf_export_dtype: Optional dtype the forward computes parameters in (the mixed-precision param_dtype).
            fp32 parameters are exported in this dtype; buffers and parameters of modules excluded from mixed
            precision keep their dtype, as the forward uses them unconverted.
    """

    def __init__(
        self,
        model: FSDP,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        processing_class: PreTrainedTokenizer | ProcessorMixin = None,
        checkpoint_config: DictConfig = None,
        trust_remote_code: bool = False,
        per_tensor_param_fn: Optional[
            Callable[[], tuple[Generator[tuple[str, torch.Tensor], None, None], Optional[dict]]]
        ] = None,
        hf_export_dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        if processing_class is None and "tokenizer" in kwargs:
            warnings.warn(
                "`tokenizer` is deprecated. use `processing_class` instead.", DeprecationWarning, stacklevel=2
            )
            processing_class = kwargs.pop("tokenizer")

        super().__init__(
            model,
            optimizer,
            lr_scheduler=lr_scheduler,
            processing_class=processing_class,
            checkpoint_config=checkpoint_config,
        )
        self.trust_remote_code = trust_remote_code
        if self.should_save_hf_model and per_tensor_param_fn is None:
            raise ValueError("Saving 'hf_model' requires `per_tensor_param_fn` to stream the full HF weights.")
        self.per_tensor_param_fn = per_tensor_param_fn
        self.hf_export_dtype = hf_export_dtype
        self._async_lock = threading.Lock()
        self._async_executor: Optional[ThreadPoolExecutor] = None
        self._async_futures: dict[str, Future] = {}
        self._async_receipts: dict[str, WorkerSaveReceipt] = {}
        self._copy_stream: Optional[Any] = None
        self._spawn_writer: Any = None
        self._borrow_registry: Any = None

    def _to_export_names(self, unwrap_model: torch.nn.Module, names) -> set[str]:
        """Map module FQNs to the HF names ``per_tensor_param_fn`` yields."""
        names = normalize_peft_param_name(dict.fromkeys(clean_tensor_name(name) for name in names))
        return set(convert_weight_keys(names, unwrap_model))

    def _get_dtype_preserved_names(self, unwrap_model: torch.nn.Module) -> set[str]:
        """Tensors the forward uses in their stored dtype: buffers and params of mixed-precision-ignored modules."""
        names = [name for name, _ in unwrap_model.named_buffers()]
        get_ignored_modules = getattr(unwrap_model, "get_ignore_modules_in_mixed_precision", None)
        ignored_classes = get_ignored_modules() if get_ignored_modules is not None else None
        if ignored_classes:
            for module_name, module in unwrap_model.named_modules():
                if isinstance(module, ignored_classes):
                    names.extend(f"{module_name}.{name}" for name, _ in module.named_parameters())
        return self._to_export_names(unwrap_model, names)

    def _get_tied_alias_names(self, unwrap_model: torch.nn.Module) -> set[str]:
        """Names of tied aliases (e.g. ``lm_head.weight``), which HF re-ties on load and must not be saved."""
        return self._to_export_names(unwrap_model, unwrap_model.get_expanded_tied_weights_keys(all_submodels=True))

    def _save_hf_weights_from_per_tensor_param(self, hf_local_path: str, max_shard_bytes: int = 5 * 1024**3):
        """Stream HF-format weights from ``per_tensor_param_fn`` into safetensors shards on rank 0.

        Host memory peaks at about one shard instead of the whole model, so models larger than host
        memory can be exported. fp32 parameters are narrowed to ``hf_export_dtype``.
        """
        per_tensor_param, _ = self.per_tensor_param_fn()
        weights = iter(per_tensor_param)
        with sync_checkpoint_errors("HF export"):
            try:
                if self.rank == 0:
                    self._write_hf_shards(hf_local_path, weights, max_shard_bytes)
            finally:
                # Non-writers and a failed writer must still join the remaining weight collectives.
                for _ in weights:
                    pass

    def _write_hf_shards(self, hf_local_path: str, weights: Iterator[tuple[str, torch.Tensor]], max_shard_bytes: int):
        """Write the shards and index on rank 0 while consuming the shared weight stream."""
        unwrap_model = getattr(self.model, "_fsdp_wrapped_module", self.model)
        tied_aliases = self._get_tied_alias_names(unwrap_model)
        preserved_names = self._get_dtype_preserved_names(unwrap_model)

        shard, shard_bytes, total_size = {}, 0, 0
        tmp_shards: list[tuple[str, list[str]]] = []

        def flush_shard():
            nonlocal shard, shard_bytes
            tmp_path = os.path.join(hf_local_path, f"model-{len(tmp_shards) + 1:05d}.safetensors.tmp")
            save_file(shard, tmp_path, metadata={"format": "pt"})
            tmp_shards.append((tmp_path, list(shard)))
            shard, shard_bytes = {}, 0

        for name, tensor in weights:
            if name in tied_aliases:
                continue
            if self.hf_export_dtype is not None and tensor.dtype == torch.float32 and name not in preserved_names:
                tensor = tensor.to(self.hf_export_dtype)
            nbytes = tensor.numel() * tensor.element_size()
            if shard and shard_bytes + nbytes > max_shard_bytes:
                flush_shard()
            # Yielded tensors may be views of a buffer the generator overwrites later (EP broadcast),
            # so copy them out before advancing.
            shard[name] = tensor.detach().contiguous().to("cpu", copy=True)
            shard_bytes += nbytes
            total_size += nbytes

        if shard:
            flush_shard()

        weight_map = {}
        for i, (tmp_path, names) in enumerate(tmp_shards, start=1):
            file_name = f"model-{i:05d}-of-{len(tmp_shards):05d}.safetensors"
            os.replace(tmp_path, os.path.join(hf_local_path, file_name))
            weight_map.update(dict.fromkeys(names, file_name))
        index_path = os.path.join(hf_local_path, "model.safetensors.index.json")
        with open(index_path + ".tmp", "w") as f:
            json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f, indent=2)
        os.replace(index_path + ".tmp", index_path)
        log_with_rank(
            f"Saved hf_model ({len(weight_map)} tensors in {len(tmp_shards)} shards) "
            f"to {os.path.abspath(hf_local_path)}",
            rank=self.rank,
            logger=logger,
            log_only_rank_0=True,
        )

    def _get_lora_train_meta(self, unwrap_model):
        peft_config = getattr(unwrap_model, "peft_config", None)
        if not peft_config:
            return None
        if isinstance(peft_config, dict):
            peft_config = peft_config.get("default") or next(iter(peft_config.values()), None)
        if peft_config is None:
            return None

        lora_rank = int(getattr(peft_config, "r", 0) or 0)
        if lora_rank <= 0:
            return None

        lora_alpha = int(getattr(peft_config, "lora_alpha", lora_rank) or 0)
        task_type = getattr(peft_config, "task_type", None) or "CAUSAL_LM"
        if hasattr(task_type, "value"):
            task_type = task_type.value

        return {"r": lora_rank, "lora_alpha": lora_alpha, "task_type": str(task_type)}

    def _save_lora_train_meta(self, local_path: str, unwrap_model):
        lora_train_meta = self._get_lora_train_meta(unwrap_model)
        if lora_train_meta is None:
            return None

        lora_meta_path = os.path.join(local_path, "lora_train_meta.json")
        with open(lora_meta_path, "w", encoding="utf-8") as f:
            json.dump(lora_train_meta, f, ensure_ascii=False, indent=4)
        log_with_rank(
            f"Saved LoRA rank/alpha metadata to {os.path.abspath(lora_meta_path)}",
            rank=self.rank,
            logger=logger,
            log_only_rank_0=True,
        )
        return lora_meta_path

    def _has_lora(self) -> bool:
        unwrap = getattr(self.model, "_fsdp_wrapped_module", self.model)
        return hasattr(unwrap, "peft_config")

    def _backfill_optimizer_state(self, state_dict: dict) -> dict:
        """Fill in entries that a flattened DSD optimizer checkpoint does not contain.

        Engines that save through ``torch.distributed.checkpoint.state_dict`` with
        ``flatten_optimizer_state_dict=True`` (veomni's ``MultiOptimizer``) only persist
        params that already own optimizer state, i.e. params that received a gradient at
        least once. Params that never do -- the DeepSeek-V4 sparse-attention indexer for
        instance, whose forward only returns top-k indices -- are absent from the file,
        and torch's unflatten path turns each of their missing entries into an empty dict
        rather than skipping it, which then fails in ``Adam.__setstate__``. Backfilling
        from the freshly initialized optimizer mirrors what DCP's ``allow_partial_load``
        does: those params resume with default state.
        """
        if "state" in state_dict or "param_groups" in state_dict:
            # Plain optimizer state dict; torch already tolerates params without state.
            return state_dict

        current_state_dict = self.optimizer.state_dict()
        if "state" in current_state_dict or "param_groups" in current_state_dict:
            return state_dict

        missing_keys = [key for key in current_state_dict if key not in state_dict]
        if not missing_keys:
            return state_dict

        log_with_rank(
            f"{len(missing_keys)} optimizer state entries are absent from the checkpoint and keep their "
            f"initial value, e.g. {missing_keys[:5]}",
            rank=self.rank,
            logger=logger,
            log_only_rank_0=True,
        )
        return {**current_state_dict, **state_dict}

    def load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load=False):
        """
        Load an FSDP checkpoint for this rank.

        Downloads and loads:
          - model and optimizer shards
          - extra state dict (scheduler + RNG)

        Args:
            local_path: Directory with per-rank checkpoint files.
            hdfs_path: Unused (for API compatibility).
            del_local_after_load: Remove local files after loading.
        """
        if local_path is None:
            return

        # check if the checkpoint_load_contents is valid
        if self.should_load_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.load includes ['model']"
        if self.should_load_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.load includes ['optimizer']"
            )

        # every rank download its own checkpoint
        state_dict_cfg = (
            ShardedStateDictConfig(offload_to_cpu=is_device_available()) if self.should_load_model else None
        )
        optim_cfg = (
            ShardedOptimStateDictConfig(offload_to_cpu=is_device_available()) if self.should_load_optimizer else None
        )
        with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
            if self.should_load_model:
                remote_model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                local_model_path = copy_to_local(remote_model_path)
                model_state_dict = torch.load(local_model_path, weights_only=False)
                if self.is_lora_only_state_dict(model_state_dict):
                    result = self.model.load_state_dict(model_state_dict, strict=False)
                    if result is not None and result.unexpected_keys:
                        raise ValueError(
                            f"Failed to load LoRA-only checkpoint: unexpected keys {result.unexpected_keys}. "
                            f"Ensure the model has the correct LoRA adapters configured."
                        )
                    log_with_rank(
                        f"Loaded LoRA-only checkpoint ({len(model_state_dict)} keys) from {remote_model_path}",
                        rank=self.rank,
                        logger=logger,
                    )
                else:
                    self.model.load_state_dict(model_state_dict)
                    log_with_rank(f"Loaded model from {remote_model_path}", rank=self.rank, logger=logger)

            if self.should_load_optimizer:
                remote_optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                local_optim_path = copy_to_local(remote_optim_path)
                optimizer_state_dict = torch.load(local_optim_path, weights_only=False)
                optimizer_state_dict = self._backfill_optimizer_state(optimizer_state_dict)
                self.optimizer.load_state_dict(optimizer_state_dict)
                log_with_rank(f"Loaded optimizer from {remote_optim_path}", rank=self.rank, logger=logger)

        if self.should_load_extra:
            remote_extra_state_path = os.path.join(
                local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt"
            )
            local_extra_state_path = copy_to_local(remote_extra_state_path)
            extra_state_dict = torch.load(local_extra_state_path, weights_only=False)
            # recover random state
            if "rng" in extra_state_dict:
                # 'rng' may not exist for backward compatibility
                self.load_rng_state(extra_state_dict["rng"])
                log_with_rank(f"Loaded rng from {remote_extra_state_path}", rank=self.rank, logger=logger)

            lr_scheduler_state_dict = extra_state_dict["lr_scheduler"]
            if lr_scheduler_state_dict is not None and self.lr_scheduler is not None:
                self.lr_scheduler.load_state_dict(lr_scheduler_state_dict)
                log_with_rank(f"Loaded lr_scheduler from {remote_extra_state_path}", rank=self.rank, logger=logger)

        if self.rank == 0 and del_local_after_load:
            try:
                os.remove(local_model_path) if is_non_local(local_model_path) else None
                os.remove(local_optim_path) if is_non_local(local_optim_path) else None
                os.remove(local_extra_state_path) if is_non_local(local_extra_state_path) else None
            except Exception as e:
                log_with_rank(
                    f"remove local resume ckpt file after loading failed, exception {e} will be ignored",
                    rank=self.rank,
                    logger=logger,
                )

        # wait for everyone to load checkpoints
        torch.distributed.barrier()

    def save_checkpoint(self, local_path: str, hdfs_path: str = None, global_step: int = 0, max_ckpt_to_keep=None):
        """
        Save an FSDP checkpoint for this rank.

        Writes:
          - model & optimizer shard files
          - extra state dict (scheduler + RNG)
          - HF tokenizer/processor and model/config on rank 0
          - optional full HF model under 'huggingface/' if requested

        Rotates old checkpoints, keeping at most `max_ckpt_to_keep`.

        Args:
            local_path: Target directory for checkpoint files.
            hdfs_path: Unused (for API compatibility).
            global_step: Current training step (used for bookkeeping).
            max_ckpt_to_keep: Number of recent checkpoints to retain.
        """
        if local_path is None:
            return

        # record the previous global step
        self.previous_global_step = global_step

        if self.rank == 0:
            self.ensure_checkpoint_capacity(max_ckpt_to_keep)

        local_path = local_mkdir_safe(local_path)
        torch.distributed.barrier()

        # check if the checkpoint_save_contents is valid
        if self.should_save_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.save includes ['model']"
        if self.should_save_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.save includes ['optimizer']"
            )

        # every rank will save its own model and optim shard
        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=is_device_available())
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=is_device_available())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                extra_path = os.path.join(local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")

                if self.should_save_model:
                    model_state_dict = self.model.state_dict()
                    if self.should_save_lora_only and self._has_lora():
                        n_total = len(model_state_dict)
                        model_state_dict = {
                            k: v for k, v in model_state_dict.items() if "lora_" in k or ".adapter_" in k
                        }
                        if not model_state_dict:
                            raise ValueError(
                                f"save_lora_only is True and the model has a peft_config, "
                                f"but no LoRA/adapter parameters were found in the state dict. "
                                f"Total params checked: {n_total}."
                            )
                        lora_bytes = 0
                        for v in model_state_dict.values():
                            if hasattr(v, "numel") and hasattr(v, "element_size"):
                                lora_bytes += v.numel() * v.element_size()
                            elif hasattr(v, "local_shards"):
                                for shard in v.local_shards():
                                    lora_bytes += shard.tensor.numel() * shard.tensor.element_size()
                        lora_mib = lora_bytes / 1024**2
                        log_with_rank(
                            f"LoRA-only save: {len(model_state_dict)}/{n_total} params ({lora_mib:.1f} MiB)",
                            rank=self.rank,
                            logger=logger,
                            log_only_rank_0=True,
                        )
                    torch.save(model_state_dict, model_path)
                    log_with_rank(f"Saved model to {os.path.abspath(model_path)}", rank=self.rank, logger=logger)

                if self.should_save_optimizer:
                    optimizer_state_dict = self.optimizer.state_dict()
                    torch.save(optimizer_state_dict, optim_path)
                    log_with_rank(f"Saved optim to {os.path.abspath(optim_path)}", rank=self.rank, logger=logger)

                if self.should_save_extra:
                    lr_scheduler_state_dict = self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None
                    extra_state_dict = {
                        "lr_scheduler": lr_scheduler_state_dict,
                        "rng": self.get_rng_state(),
                    }
                    torch.save(extra_state_dict, extra_path)
                    log_with_rank(f"Saved extra_state to {os.path.abspath(extra_path)}", rank=self.rank, logger=logger)

        if self.rank == 0:
            # Save HF tokenizer/processor and model config on rank 0 to huggingface/ directory, no matter whether
            # huggingface model is requested to be saved or not.

            if fsdp_version(self.model) == 1:
                unwrap_model = self.model._fsdp_wrapped_module
            else:
                unwrap_model = self.model

            hf_config_tokenizer_path = os.path.join(local_path, "huggingface")
            local_mkdir_safe(hf_config_tokenizer_path)
            model_config = unwrap_model.config
            # Some model's name_or_path is empty if not initialized from pretrained,
            # in this cases, we don't save generation config.
            if unwrap_model.can_generate() and hasattr(model_config, "name_or_path") and model_config.name_or_path:
                copy_generation_config(model_config.name_or_path, hf_config_tokenizer_path)

            if hasattr(model_config, "auto_map") and None in model_config.auto_map:
                model_config.auto_map = {k: v for k, v in model_config.auto_map.items() if k is not None}

            if self.should_save_hf_model and self.hf_export_dtype is not None:
                # Record the exported weight dtype instead of the training dtype the model was built with.
                model_config = copy.deepcopy(model_config)
                for cfg in (model_config, *(getattr(model_config, k, None) for k in model_config.sub_configs)):
                    if cfg is not None:
                        cfg.dtype = self.hf_export_dtype

            model_config.save_pretrained(hf_config_tokenizer_path)
            if self.processing_class is not None:
                self.processing_class.save_pretrained(hf_config_tokenizer_path)
            log_with_rank(
                f"Saved model config and tokenizer class to {os.path.abspath(hf_config_tokenizer_path)}",
                rank=self.rank,
                logger=logger,
                log_only_rank_0=True,
            )

            # If we have a custom model, we copy the file defining it in the folder and set the attributes so it can be
            # loaded from the Hub.
            if hasattr(model_config, "auto_map"):
                # custom_object_save copies the source of type(obj).__module__, so it needs the base
                # model's module. For a PEFT model unwrap_model is the PeftModel wrapper, so unwrap it
                # first; get_base_model() is peft-only (a plain model lacks it and is passed through).
                save_obj = unwrap_model.get_base_model() if hasattr(unwrap_model, "get_base_model") else unwrap_model
                custom_object_save(save_obj, hf_config_tokenizer_path, config=model_config)

            # Also save runtime FSDP config
            fsdp_config_path = os.path.join(local_path, "fsdp_config.json")
            fsdp_config = FSDPConfig(
                FSDP_version=fsdp_version(self.model),
                world_size=self.world_size,
            )
            with open(fsdp_config_path, "w") as f:
                json.dump(asdict(fsdp_config), f, indent=4)
            self._save_lora_train_meta(local_path, unwrap_model)

        # wait for everyone to dump to local
        torch.distributed.barrier()

        if self.should_save_hf_model:
            self._save_hf_weights_from_per_tensor_param(os.path.join(local_path, "huggingface"))

        if self.rank == 0:
            self.register_checkpoint(local_path, max_ckpt_to_keep)

    def _get_async_executor(self) -> ThreadPoolExecutor:
        if self._async_executor is None:
            self._async_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"fsdp_ckpt_r{self.rank}")
        return self._async_executor

    def _freeze_tensor_to_cpu(self, tensor: torch.Tensor, copy_stream: Optional[Any]) -> torch.Tensor:
        if DTensor is not None and isinstance(tensor, DTensor):
            frozen_local = self._freeze_tensor_to_cpu(tensor._local_tensor, copy_stream)
            return DTensor.__new__(DTensor, frozen_local, tensor._spec, requires_grad=False)
        if type(tensor).__name__ == "ShardedTensor":
            return copy.deepcopy(tensor.detach())
        detached = tensor.detach()
        if detached.is_cuda:
            dst = torch.empty(detached.shape, dtype=detached.dtype, device="cpu")
            if copy_stream is not None:
                with get_torch_device().stream(copy_stream):
                    dst.copy_(detached, non_blocking=True)
            else:
                dst.copy_(detached, non_blocking=False)
            return dst
        # Already on CPU: explicit .clone() prevents aliasing with live CPU parameters/optimizer state.
        return detached.clone()

    def _freeze_object_to_cpu(self, obj: Any, copy_stream: Optional[Any]) -> Any:
        if isinstance(obj, torch.Tensor):
            return self._freeze_tensor_to_cpu(obj, copy_stream)
        if isinstance(obj, OrderedDict):
            return OrderedDict((k, self._freeze_object_to_cpu(v, copy_stream)) for k, v in obj.items())
        if isinstance(obj, dict):
            return {k: self._freeze_object_to_cpu(v, copy_stream) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._freeze_object_to_cpu(v, copy_stream) for v in obj]
        if isinstance(obj, tuple):
            return tuple(self._freeze_object_to_cpu(v, copy_stream) for v in obj)
        if isinstance(obj, int | float | bool | str | bytes | type(None)):
            return obj
        return copy.deepcopy(obj)

    def _capture_frozen_snapshot(self, local_path: str) -> tuple[dict[str, Any], float]:
        """Synchronously capture an isolated CPU snapshot so training can mutate live state immediately."""
        t0 = time.monotonic_ns()
        if self.should_save_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.save includes ['model']"
        if self.should_save_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.save includes ['optimizer']"
            )

        use_cuda = is_device_available()
        copy_stream: Optional[Any] = None
        if use_cuda:
            if self._copy_stream is None:
                self._copy_stream = get_torch_device().Stream()
            copy_stream = self._copy_stream
            copy_stream.wait_stream(get_torch_device().current_stream())

        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=use_cuda)
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=use_cuda)

        frozen_model: Optional[dict[str, Any]] = None
        frozen_optim: Optional[dict[str, Any]] = None
        frozen_extra: Optional[dict[str, Any]] = None
        hf_meta: Optional[dict[str, Any]] = None
        fg_hf_paths: list[str] = []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                if self.should_save_model:
                    raw_model = self.model.state_dict()
                    if self.should_save_lora_only and self._has_lora():
                        n_total = len(raw_model)
                        raw_model = {k: v for k, v in raw_model.items() if "lora_" in k or ".adapter_" in k}
                        if not raw_model:
                            raise ValueError(
                                f"save_lora_only is True and the model has a peft_config, "
                                f"but no LoRA/adapter parameters were found in the state dict. "
                                f"Total params checked: {n_total}."
                            )
                    frozen_model = self._freeze_object_to_cpu(raw_model, copy_stream)
                    del raw_model
                if self.should_save_optimizer:
                    raw_optim = self.optimizer.state_dict()
                    frozen_optim = self._freeze_object_to_cpu(raw_optim, copy_stream)
                    del raw_optim
                if self.should_save_extra:
                    raw_extra = {
                        "lr_scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                        "rng": self.get_rng_state(),
                    }
                    frozen_extra = self._freeze_object_to_cpu(raw_extra, copy_stream)
                    del raw_extra

        if self.should_save_hf_model:
            hf_dir = os.path.join(local_path, "huggingface")
            local_mkdir_safe(hf_dir)
            self._save_hf_weights_from_per_tensor_param(hf_dir)
            torch.distributed.barrier()
            if self.rank == 0:
                for dirpath, _dirnames, filenames in os.walk(hf_dir):
                    for fname in sorted(filenames):
                        fpath = os.path.join(dirpath, fname)
                        fsync_file(fpath)
                        fg_hf_paths.append(fpath)

        if self.rank == 0:
            unwrap_model = self.model._fsdp_wrapped_module if fsdp_version(self.model) == 1 else self.model
            model_config = copy.deepcopy(unwrap_model.config)
            if self.should_save_hf_model and self.hf_export_dtype is not None:
                for cfg in (model_config, *(getattr(model_config, k, None) for k in model_config.sub_configs)):
                    if cfg is not None:
                        cfg.dtype = self.hf_export_dtype
            save_obj = unwrap_model.get_base_model() if hasattr(unwrap_model, "get_base_model") else unwrap_model
            hf_meta = {
                "model_config": model_config,
                "can_generate": bool(unwrap_model.can_generate()),
                "name_or_path": getattr(model_config, "name_or_path", None),
                "fsdp_version": fsdp_version(self.model),
                "has_auto_map": hasattr(model_config, "auto_map"),
                "save_obj": save_obj if hasattr(model_config, "auto_map") else None,
                "lora_train_meta": copy.deepcopy(self._get_lora_train_meta(unwrap_model)),
            }

        if copy_stream is not None:
            copy_event = get_torch_device().Event()
            copy_event.record(copy_stream)
            copy_event.synchronize()

        fg_freeze_ms = (time.monotonic_ns() - t0) / 1e6
        snapshot = {
            "local_path": local_path,
            "model": frozen_model,
            "optimizer": frozen_optim,
            "extra": frozen_extra,
            "hf_meta": hf_meta,
            "fg_hf_paths": fg_hf_paths,
        }
        return snapshot, fg_freeze_ms

    def _persist_frozen_snapshot(
        self,
        *,
        snapshot: dict[str, Any],
        staging_root: str,
        run_id: str,
        attempt_id: str,
        global_step: int,
        role: str,
        storage_domain: str,
        fg_freeze_ms: float,
        backpressure_ms: float,
        write_barrier_hook: Optional[Callable[[str, int], None]] = None,
    ) -> WorkerSaveReceipt:
        """Pure-CPU background persistence: zero CUDA calls and zero distributed collectives."""
        local_path = snapshot["local_path"]
        artifacts: list[FileArtifactEntry] = []
        stage_label = "persist"
        try:
            if write_barrier_hook is not None:
                write_barrier_hook(attempt_id, self.rank)

            os.makedirs(local_path, exist_ok=True)
            written_paths: list[str] = list(snapshot.get("fg_hf_paths", ()))

            if snapshot["model"] is not None:
                stage_label = "persist_model"
                model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                torch.save(snapshot["model"], model_path)
                fsync_file(model_path)
                written_paths.append(model_path)

            if snapshot["optimizer"] is not None:
                stage_label = "persist_optimizer"
                optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                torch.save(snapshot["optimizer"], optim_path)
                fsync_file(optim_path)
                written_paths.append(optim_path)

            if snapshot["extra"] is not None:
                stage_label = "persist_extra"
                extra_path = os.path.join(local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")
                torch.save(snapshot["extra"], extra_path)
                fsync_file(extra_path)
                written_paths.append(extra_path)

            if self.rank == 0 and snapshot["hf_meta"] is not None:
                stage_label = "persist_metadata"
                hf_meta = snapshot["hf_meta"]
                hf_dir = os.path.join(local_path, "huggingface")
                os.makedirs(hf_dir, exist_ok=True)
                model_config = hf_meta["model_config"]
                if hf_meta["can_generate"] and hf_meta["name_or_path"]:
                    copy_generation_config(hf_meta["name_or_path"], hf_dir)
                if hasattr(model_config, "auto_map") and None in model_config.auto_map:
                    model_config.auto_map = {k: v for k, v in model_config.auto_map.items() if k is not None}
                model_config.save_pretrained(hf_dir)
                if self.processing_class is not None:
                    self.processing_class.save_pretrained(hf_dir)
                if hf_meta["has_auto_map"] and hf_meta["save_obj"] is not None:
                    custom_object_save(hf_meta["save_obj"], hf_dir, config=model_config)

                fsdp_config_path = os.path.join(local_path, "fsdp_config.json")
                fsdp_config = FSDPConfig(FSDP_version=hf_meta["fsdp_version"], world_size=self.world_size)
                with open(fsdp_config_path, "w", encoding="utf-8") as f:
                    json.dump(asdict(fsdp_config), f, indent=4)
                    f.flush()
                    os.fsync(f.fileno())
                written_paths.append(fsdp_config_path)

                if hf_meta["lora_train_meta"] is not None:
                    lora_meta_path = os.path.join(local_path, "lora_train_meta.json")
                    with open(lora_meta_path, "w", encoding="utf-8") as f:
                        json.dump(hf_meta["lora_train_meta"], f, ensure_ascii=False, indent=4)
                        f.flush()
                        os.fsync(f.fileno())
                    written_paths.append(lora_meta_path)

                for dirpath, _dirnames, filenames in os.walk(hf_dir):
                    for fname in sorted(filenames):
                        fpath = os.path.join(dirpath, fname)
                        if fpath not in written_paths:
                            fsync_file(fpath)
                            written_paths.append(fpath)
                fsync_dir(hf_dir)

            fsync_dir(local_path)
            seen: set[str] = set()
            for p in written_paths:
                if p not in seen:
                    seen.add(p)
                    artifacts.append(compute_file_artifact(p, staging_root))

            receipt = WorkerSaveReceipt(
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=global_step,
                role=role,
                rank=self.rank,
                world_size=self.world_size,
                storage_domain=storage_domain,
                stage=SaveStage.PERSISTED,
                files=tuple(artifacts),
                fg_freeze_ms=fg_freeze_ms,
                backpressure_ms=backpressure_ms,
                persisted_ts_ns=time.monotonic_ns(),
            )
        except Exception as exc:
            receipt = WorkerSaveReceipt(
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=global_step,
                role=role,
                rank=self.rank,
                world_size=self.world_size,
                storage_domain=storage_domain,
                stage=SaveStage.FAILED,
                files=(),
                fg_freeze_ms=fg_freeze_ms,
                backpressure_ms=backpressure_ms,
                persisted_ts_ns=time.monotonic_ns(),
                error_type=type(exc).__name__,
                error_message=str(exc),
                remote_traceback=traceback.format_exc(),
                failed_stage=stage_label,
            )
        finally:
            snapshot.clear()
            gc.collect()
            _trim_host_heap()

        with self._async_lock:
            self._async_receipts[attempt_id] = receipt
        return receipt

    def save_checkpoint_coordinated(
        self,
        *,
        local_path: str,
        staging_root: str,
        run_id: str,
        attempt_id: str,
        global_step: int,
        role: str = "actor",
        storage_domain: str = "local",
    ) -> WorkerSaveReceipt:
        """Synchronous save into coordinator staging dir with fsync + checksum, no worker-side GC."""
        self.previous_global_step = global_step
        snapshot, fg_freeze_ms = self._capture_frozen_snapshot(local_path)
        return self._persist_frozen_snapshot(
            snapshot=snapshot,
            staging_root=staging_root,
            run_id=run_id,
            attempt_id=attempt_id,
            global_step=global_step,
            role=role,
            storage_domain=storage_domain,
            fg_freeze_ms=fg_freeze_ms,
            backpressure_ms=0.0,
        )

    def _get_spawn_writer(self, *, staging_budget_mb: Optional[int] = None, writer_nice: int = 19):
        if self._spawn_writer is None:
            from verl.workers.engine.bounded_staging import (
                IsolatedSpawnWriter,
                NodeMemoryAdmissionController,
                OffloadBorrowRegistry,
            )

            budget_mb = staging_budget_mb
            if budget_mb is None and self.checkpoint_config is not None:
                budget_mb = self.checkpoint_config.get("staging_budget_mb", None)
            chunk_mb = (
                int(self.checkpoint_config.get("streaming_chunk_mb", 640))
                if self.checkpoint_config is not None
                else 640
            )
            enable_pin = (
                bool(self.checkpoint_config.get("enable_cuda_host_pin", True))
                if self.checkpoint_config is not None
                else True
            )
            if budget_mb is None:
                # Default 64 GiB max pool with cold-start pool >= 1 streaming ring slot
                max_bytes = 64 * 1024 * 1024 * 1024
            else:
                max_bytes = max(64, int(budget_mb)) * 1024 * 1024

            ring_slot_bytes = min(max_bytes, max(64, chunk_mb) * 1024 * 1024)
            min_init = 2 * ring_slot_bytes if budget_mb is not None else ring_slot_bytes
            init_bytes = min(max_bytes, max(min_init, 256 * 1024 * 1024))

            admission = NodeMemoryAdmissionController(
                initial_pool_bytes=init_bytes,
                max_pool_bytes=max_bytes,
                headroom_bytes=256 * 1024 * 1024,
            )
            self._spawn_writer = IsolatedSpawnWriter(
                admission=admission,
                nice_value=writer_nice,
                ring_slot_bytes=ring_slot_bytes,
                enable_cuda_host_pin=enable_pin,
            )
            if self._borrow_registry is None:
                self._borrow_registry = OffloadBorrowRegistry(allow_cow_fallback=True)
        return self._spawn_writer

    def _save_checkpoint_async_spawn(
        self,
        *,
        local_path: str,
        staging_root: str,
        run_id: str,
        attempt_id: str,
        global_step: int,
        role: str,
        storage_domain: str,
        max_in_flight_epochs: int,
        staging_budget_mb: Optional[int],
        writer_nice: int,
        use_offload_borrow: bool,
    ) -> WorkerSaveReceipt:
        """PR #2 opt-in async save via bounded memfd staging & isolated spawn writer subprocess."""
        writer = self._get_spawn_writer(staging_budget_mb=staging_budget_mb, writer_nice=writer_nice)
        epoch_wait_ms = writer.wait_for_slot(max_in_flight_epochs)
        freeze_start_ns = time.monotonic_ns()

        if self.should_save_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.save includes ['model']"
        if self.should_save_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.save includes ['optimizer']"
            )

        use_cuda = is_device_available() and torch.cuda.is_available()
        copy_stream: Optional[torch.cuda.Stream] = None
        if use_cuda:
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream()
            copy_stream = self._copy_stream
            copy_stream.wait_stream(torch.cuda.current_stream())

        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=use_cuda)
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=use_cuda)

        artifacts: list[tuple[str, str, Any]] = []
        prewritten_paths: list[str] = []
        json_files: list[tuple[str, Any]] = []

        os.makedirs(local_path, exist_ok=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                if self.should_save_model:
                    raw_model = self.model.state_dict()
                    if self.should_save_lora_only and self._has_lora():
                        raw_model = {k: v for k, v in raw_model.items() if "lora_" in k or ".adapter_" in k}
                    model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                    artifacts.append(("persist_model", model_path, raw_model))
                if self.should_save_optimizer:
                    raw_optim = self.optimizer.state_dict()
                    optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                    artifacts.append(("persist_optimizer", optim_path, raw_optim))
                if self.should_save_extra:
                    raw_extra = {
                        "lr_scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                        "rng": self.get_rng_state(),
                    }
                    extra_path = os.path.join(
                        local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt"
                    )
                    artifacts.append(("persist_extra", extra_path, raw_extra))

        if self.should_save_hf_model:
            hf_dir = os.path.join(local_path, "huggingface")
            local_mkdir_safe(hf_dir)
            self._save_hf_weights_from_per_tensor_param(hf_dir)
            torch.distributed.barrier()

        if self.rank == 0:
            unwrap_model = self.model._fsdp_wrapped_module if fsdp_version(self.model) == 1 else self.model
            model_config = copy.deepcopy(unwrap_model.config)
            if self.should_save_hf_model and self.hf_export_dtype is not None:
                for cfg in (model_config, *(getattr(model_config, k, None) for k in model_config.sub_configs)):
                    if cfg is not None:
                        cfg.dtype = self.hf_export_dtype
            hf_dir = os.path.join(local_path, "huggingface")
            os.makedirs(hf_dir, exist_ok=True)
            if unwrap_model.can_generate() and getattr(model_config, "name_or_path", None):
                copy_generation_config(model_config.name_or_path, hf_dir)
            if hasattr(model_config, "auto_map") and None in model_config.auto_map:
                model_config.auto_map = {k: v for k, v in model_config.auto_map.items() if k is not None}
            model_config.save_pretrained(hf_dir)
            if self.processing_class is not None:
                self.processing_class.save_pretrained(hf_dir)
            if hasattr(model_config, "auto_map"):
                save_obj = unwrap_model.get_base_model() if hasattr(unwrap_model, "get_base_model") else unwrap_model
                custom_object_save(save_obj, hf_dir, config=model_config)
            for dirpath, _dirnames, filenames in os.walk(hf_dir):
                for fname in sorted(filenames):
                    fpath = os.path.join(dirpath, fname)
                    fsync_file(fpath)
                    prewritten_paths.append(fpath)
            fsync_dir(hf_dir)

            fsdp_config = FSDPConfig(FSDP_version=fsdp_version(self.model), world_size=self.world_size)
            json_files.append((os.path.join(local_path, "fsdp_config.json"), asdict(fsdp_config)))
            lora_meta = self._get_lora_train_meta(unwrap_model)
            if lora_meta is not None:
                json_files.append((os.path.join(local_path, "lora_train_meta.json"), lora_meta))

        borrow_reg = self._borrow_registry if use_offload_borrow else None
        frozen_receipt = writer.submit_epoch_artifacts_streaming(
            artifacts=artifacts,
            local_path=local_path,
            staging_root=staging_root,
            run_id=run_id,
            attempt_id=attempt_id,
            global_step=global_step,
            role=role,
            rank=self.rank,
            world_size=self.world_size,
            storage_domain=storage_domain,
            copy_stream=copy_stream,
            borrow_registry=borrow_reg,
            prewritten_paths=prewritten_paths,
            json_files=json_files,
            epoch_wait_ms=epoch_wait_ms,
            freeze_start_ns=freeze_start_ns,
        )
        artifacts.clear()
        gc.collect()
        _trim_host_heap()
        with self._async_lock:
            self._async_receipts[attempt_id] = frozen_receipt
        return frozen_receipt

    def save_checkpoint_async(
        self,
        *,
        local_path: str,
        staging_root: str,
        run_id: str,
        attempt_id: str,
        global_step: int,
        role: str = "actor",
        storage_domain: str = "local",
        max_in_flight_epochs: int = 1,
        write_barrier_hook: Optional[Callable[[str, int], None]] = None,
        use_spawn_writer: Optional[bool] = None,
        staging_budget_mb: Optional[int] = None,
        writer_nice: Optional[int] = None,
        use_offload_borrow: Optional[bool] = None,
    ) -> WorkerSaveReceipt:
        """Two-stage async save: foreground SOURCE_FROZEN snapshot + background CPU-only serialization/fsync."""
        self.previous_global_step = global_step

        cfg_spawn = (
            bool(self.checkpoint_config.get("use_spawn_writer", False))
            if self.checkpoint_config is not None
            else False
        )
        spawn_enabled = cfg_spawn if use_spawn_writer is None else bool(use_spawn_writer)
        if spawn_enabled and write_barrier_hook is None:
            cfg_nice = int(self.checkpoint_config.get("writer_nice", 19)) if self.checkpoint_config is not None else 19
            cfg_borrow = (
                bool(self.checkpoint_config.get("use_offload_borrow", False))
                if self.checkpoint_config is not None
                else False
            )
            return self._save_checkpoint_async_spawn(
                local_path=local_path,
                staging_root=staging_root,
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=global_step,
                role=role,
                storage_domain=storage_domain,
                max_in_flight_epochs=max_in_flight_epochs,
                staging_budget_mb=staging_budget_mb,
                writer_nice=cfg_nice if writer_nice is None else int(writer_nice),
                use_offload_borrow=cfg_borrow if use_offload_borrow is None else bool(use_offload_borrow),
            )

        # Enforce max_in_flight_epochs backpressure BEFORE allocating the next CPU snapshot.
        bp_t0 = time.monotonic_ns()
        while True:
            with self._async_lock:
                active = [f for f in self._async_futures.values() if not f.done()]
            if len(active) < max(1, max_in_flight_epochs):
                break
            futures_wait([active[0]])
        backpressure_ms = (time.monotonic_ns() - bp_t0) / 1e6

        snapshot, fg_freeze_ms = self._capture_frozen_snapshot(local_path)
        frozen_receipt = WorkerSaveReceipt(
            run_id=run_id,
            attempt_id=attempt_id,
            global_step=global_step,
            role=role,
            rank=self.rank,
            world_size=self.world_size,
            storage_domain=storage_domain,
            stage=SaveStage.SOURCE_FROZEN,
            fg_freeze_ms=fg_freeze_ms,
            backpressure_ms=backpressure_ms,
        )
        with self._async_lock:
            self._async_receipts[attempt_id] = frozen_receipt
            executor = self._get_async_executor()
            fut = executor.submit(
                self._persist_frozen_snapshot,
                snapshot=snapshot,
                staging_root=staging_root,
                run_id=run_id,
                attempt_id=attempt_id,
                global_step=global_step,
                role=role,
                storage_domain=storage_domain,
                fg_freeze_ms=fg_freeze_ms,
                backpressure_ms=backpressure_ms,
                write_barrier_hook=write_barrier_hook,
            )
            self._async_futures[attempt_id] = fut
        return frozen_receipt

    def poll_async_saves(self, attempt_ids: list[str]) -> list[WorkerSaveReceipt]:
        """O(1) non-blocking status read; never joins, never touches CUDA or collectives."""
        if self._spawn_writer is not None:
            for rec in self._spawn_writer.poll(attempt_ids):
                with self._async_lock:
                    self._async_receipts[rec.attempt_id] = rec
        results: list[WorkerSaveReceipt] = []
        with self._async_lock:
            for aid in attempt_ids:
                fut = self._async_futures.get(aid)
                if fut is not None and fut.done():
                    self._async_futures.pop(aid, None)
                rec = self._async_receipts.get(aid)
                if rec is not None:
                    results.append(rec)
        return results

    def wait_async_saves(self, attempt_ids: list[str], timeout_s: Optional[float] = None) -> list[WorkerSaveReceipt]:
        """Wait up to timeout_s for specified attempt futures; timeout never invalidates or reuses buffers."""
        if self._spawn_writer is not None:
            for rec in self._spawn_writer.wait(attempt_ids, timeout_s=timeout_s or 120.0):
                with self._async_lock:
                    self._async_receipts[rec.attempt_id] = rec
        with self._async_lock:
            futs = [self._async_futures[aid] for aid in attempt_ids if aid in self._async_futures]
        if futs:
            futures_wait(futs, timeout=timeout_s)
        return self.poll_async_saves(attempt_ids)

    def close_async_writer(self, wait: bool = True) -> None:
        if self._spawn_writer is not None:
            self._spawn_writer.close()
            self._spawn_writer = None
        if self._async_executor is not None:
            self._async_executor.shutdown(wait=wait)
            self._async_executor = None
