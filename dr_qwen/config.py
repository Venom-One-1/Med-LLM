from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class LoraHyperParams:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    bias: str = "none"


@dataclass
class ModelConfig:
    model_name_or_path: str
    prompt_template: str = (
        "Assess the diabetic retinopathy grade for this fundus image. Output a class from 0 to 4."
    )
    num_classes: int = 5
    image_size: int = 1024
    dropout: float = 0.1
    trust_remote_code: bool = True
    attn_implementation: str | None = "sdpa"
    stage: int = 1
    stage1_lora_targets: list[str] = field(default_factory=list)
    stage2_lora_targets: list[str] = field(default_factory=list)
    lora: LoraHyperParams = field(default_factory=LoraHyperParams)


@dataclass
class DataConfig:
    train_manifest: str
    val_manifest: str
    image_root: str
    test_manifest: str | None = None
    image_column: str = "image_name"
    label_column: str = "label"
    patient_id_column: str | None = "patient_id"
    eye_id_column: str | None = "eye_id"
    num_workers: int = 4
    ce_weight_mode: str = "effective_num"
    effective_num_beta: float = 0.9999
    use_weighted_sampler: bool = True
    crop_black_border: bool = True
    train_horizontal_flip_prob: float = 0.5
    train_rotation_degrees: float = 7.0
    train_brightness_jitter: float = 0.08
    train_contrast_jitter: float = 0.08


@dataclass
class TrainConfig:
    output_dir: str
    seed: int = 42
    epochs: int = 12
    train_batch_size: int = 1
    eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    gradient_checkpointing: bool = True
    bf16: bool = True
    max_grad_norm: float = 1.0
    head_lr: float = 1e-3
    lora_lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    log_every_n_steps: int = 10
    eval_every_n_steps: int = 0
    save_every_eval: bool = True
    early_stopping_patience: int = 4
    metric_for_best_model: str = "qwk"
    greater_is_better: bool = True
    tta_views: int = 2
    ordinal_loss_weight: float = 0.5
    dataloader_drop_last: bool = False
    resume_from_checkpoint: str | None = None


@dataclass
class EvalConfig:
    split: str = "val"
    tta_views: int = 2


@dataclass
class ExperimentConfig:
    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    eval: EvalConfig = field(default_factory=EvalConfig)


def _coerce_dataclass(data: dict[str, Any], cls: type[Any]) -> Any:
    field_values: dict[str, Any] = {}
    type_hints = get_type_hints(cls)
    for name in cls.__dataclass_fields__:
        if name not in data:
            continue
        value = data[name]
        nested_type = type_hints.get(name)
        if hasattr(nested_type, "__dataclass_fields__") and isinstance(value, dict):
            field_values[name] = _coerce_dataclass(value, nested_type)
        else:
            field_values[name] = value
    return cls(**field_values)


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    raw_text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        raw = yaml.safe_load(raw_text)
    elif config_path.suffix.lower() == ".json":
        raw = json.loads(raw_text)
    else:
        raise ValueError(f"Unsupported config format: {config_path}")

    model = _coerce_dataclass(raw["model"], ModelConfig)
    data = _coerce_dataclass(raw["data"], DataConfig)
    train = _coerce_dataclass(raw["train"], TrainConfig)
    eval_config = _coerce_dataclass(raw.get("eval", {}), EvalConfig)
    return ExperimentConfig(model=model, data=data, train=train, eval=eval_config)
