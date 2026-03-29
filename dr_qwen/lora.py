from __future__ import annotations

from peft import LoraConfig
from peft import get_peft_model

from .config import ExperimentConfig


def select_lora_targets(config: ExperimentConfig) -> list[str]:
    if config.model.stage == 1:
        return config.model.stage1_lora_targets
    if config.model.stage == 2:
        return config.model.stage2_lora_targets
    raise ValueError(f"Unsupported training stage: {config.model.stage}")


def apply_lora(backbone, config: ExperimentConfig):
    targets = select_lora_targets(config)
    if not targets:
        raise ValueError("LoRA target module list is empty.")

    lora_config = LoraConfig(
        r=config.model.lora.r,
        lora_alpha=config.model.lora.alpha,
        lora_dropout=config.model.lora.dropout,
        bias=config.model.lora.bias,
        target_modules=targets,
        task_type=None,
    )
    return get_peft_model(backbone, lora_config)
