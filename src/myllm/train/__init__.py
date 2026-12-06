from __future__ import annotations

from .checkpoint import (
    CheckpointManager,
    CursorDataLoader,
    capture_rng_state,
    restore_rng_state,
)
from .common import (
    append_jsonl,
    configure_cuda_backend,
    get_vram_gb,
    maybe_compile_model,
    register_cli_signals,
    resolve_device_and_dtype,
    seed_everything,
)
from .controller import TrainingController
from .dpo import DPOTrainer
from .lora_utils import (
    apply_lora_to_model,
    ensure_fp32_moe_biases,
    get_loop_control_state_dict,
    get_moe_bias_state_dict,
    load_base_safetensors,
    load_loop_controls,
    load_moe_bias_state_dict,
    merge_sft_into_base,
    save_loop_controls,
    unfreeze_loop_controls,
    unwrap_model,
)
from .optim import MuonAdamW, is_muon_parameter, partition_parameters, zeropower_via_newtonschulz5
from .pretrain import PretrainTrainer
from .scheduler import WSDScheduler
from .sft import SFTTrainer

__all__ = [
    "CheckpointManager",
    "CursorDataLoader",
    "DPOTrainer",
    "MuonAdamW",
    "PretrainTrainer",
    "SFTTrainer",
    "TrainingController",
    "WSDScheduler",
    "apply_lora_to_model",
    "capture_rng_state",
    "ensure_fp32_moe_biases",
    "get_loop_control_state_dict",
    "get_moe_bias_state_dict",
    "is_muon_parameter",
    "load_base_safetensors",
    "load_loop_controls",
    "load_moe_bias_state_dict",
    "merge_sft_into_base",
    "partition_parameters",
    "restore_rng_state",
    "save_loop_controls",
    "unfreeze_loop_controls",
    "unwrap_model",
    "zeropower_via_newtonschulz5",
]
