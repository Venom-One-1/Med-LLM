from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .config import ExperimentConfig
from .losses import ordinal_bce_loss
from .losses import weighted_cross_entropy


@dataclass
class ModelOutput:
    logits: torch.Tensor
    ordinal_logits: torch.Tensor
    probs: torch.Tensor
    pooled_features: torch.Tensor
    loss: torch.Tensor | None = None


class CoralOrdinalHead(nn.Module):
    def __init__(self, hidden_size: int, num_thresholds: int) -> None:
        super().__init__()
        self.weight = nn.Linear(hidden_size, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_thresholds))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base = self.weight(hidden_states) 
        return base + self.bias.unsqueeze(0) # [batch_size, num_thresholds]


class ClassificationHead(nn.Module):
    def __init__(self, hidden_size: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(hidden_states))


def _load_transformers_builders() -> tuple[Any, Any]:
    from transformers import AutoModel
    from transformers import AutoProcessor

    return AutoModel, AutoProcessor


def build_processor(config: ExperimentConfig) -> Any:
    _, auto_processor = _load_transformers_builders()
    return auto_processor.from_pretrained(
        config.model.model_name_or_path,
        trust_remote_code=config.model.trust_remote_code,
    )


def build_backbone(config: ExperimentConfig) -> nn.Module:
    auto_model, _ = _load_transformers_builders() 
    model_dtype = torch.bfloat16 if config.train.bf16 else torch.float16
    kwargs: dict[str, Any] = {
        "trust_remote_code": config.model.trust_remote_code,
        "dtype": model_dtype,
    }
    if config.model.attn_implementation:
        kwargs["attn_implementation"] = config.model.attn_implementation

    # 加载预训练模型
    model = auto_model.from_pretrained(config.model.model_name_or_path, **kwargs)
    if hasattr(model, "config"): # 节省训练时的显存，避免和gradient_checkpointing冲突
        model.config.use_cache = False
    # 启用transformer模型的梯度检查点功能以节省显存
    if config.train.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model


def build_image_token_mask(input_ids: torch.Tensor, backbone_config: Any) -> torch.Tensor:
    image_token_id = getattr(backbone_config, "image_token_id", None)
    vision_start_token_id = getattr(backbone_config, "vision_start_token_id", None)
    vision_end_token_id = getattr(backbone_config, "vision_end_token_id", None)

    if image_token_id is not None:
        mask = input_ids.eq(image_token_id)
        if mask.any():
            return mask

    if vision_start_token_id is None or vision_end_token_id is None:
        raise RuntimeError("Cannot locate image token positions in input_ids.")

    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for batch_index in range(input_ids.size(0)):
        sequence = input_ids[batch_index]
        # 找出所有vision_start_token_id的位置, 并且展开成一维索引列表, e.g. [2, 4, 10]
        start_positions = torch.nonzero(sequence.eq(vision_start_token_id), as_tuple=False).flatten()
        end_positions = torch.nonzero(sequence.eq(vision_end_token_id), as_tuple=False).flatten()
        if len(start_positions) == 0 or len(end_positions) == 0:
            continue
        start = int(start_positions[0].item()) + 1 # 左闭右开
        end = int(end_positions[0].item())
        if end > start:
            mask[batch_index, start:end] = True
    if not mask.any():
        raise RuntimeError("Failed to build an image token mask from the model inputs.")
    return mask


def masked_mean_pool(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # hidden_states: [batch_size, seq_len, hidden_size], mask: [batch_size, seq_len]
    mask = mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1) # [batch_size, hidden_size]
    denom = mask.sum(dim=1).clamp_min(1.0) # [batch_size, 1]
    return summed / denom


class DRQwenClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, config: ExperimentConfig) -> None:
        super().__init__()
        self.backbone = backbone
        hidden_size = int(backbone.config.text_config.hidden_size) # hidden size: 1024
        self.classifier = ClassificationHead(
            hidden_size=hidden_size, # 1024
            num_classes=config.model.num_classes, # 5, 0~4
            dropout=config.model.dropout,
        )
        self.ordinal_head = CoralOrdinalHead(hidden_size=hidden_size, num_thresholds=config.model.num_classes - 1)
        self.num_classes = config.model.num_classes
        self.ordinal_loss_weight = config.train.ordinal_loss_weight # 0.5, 交叉熵损失和序数损失的权重比例

    def _head_dtype(self) -> torch.dtype:
        return next(self.classifier.parameters()).dtype

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        ordinal_targets: torch.Tensor | None = None,
        class_weights: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )
        last_hidden_state = outputs.hidden_states[-1] # [batch_size, seq_len, hidden_size], backbone最后一层的隐藏状态
        image_mask = build_image_token_mask(input_ids=input_ids, backbone_config=self.backbone.config) # 选择图像token
        pooled_features = masked_mean_pool(last_hidden_state, image_mask) # 图像token进行平均池化
        head_inputs = pooled_features.to(dtype=self._head_dtype()) # Ensure the head inputs are in the same dtype as the head parameters for mixed precision training
        logits = self.classifier(head_inputs)
        ordinal_logits = self.ordinal_head(head_inputs) # [batch_size, num_thresholds] 
        probs = torch.softmax(logits, dim=-1) # [batch_size, num_classes], 分类概率分布

        loss = None
        if labels is not None:
            # 给类别加权的cross-entropy损失
            ce_loss = weighted_cross_entropy(logits=logits, labels=labels, class_weights=class_weights)
            if ordinal_targets is None: # 如果没有提供预先计算好的序数标签，则构造标签
                ordinal_targets = (
                    labels.unsqueeze(1) >= torch.arange(1, self.num_classes, device=labels.device)
                ).float()
            ord_loss = ordinal_bce_loss(logits=ordinal_logits, ordinal_targets=ordinal_targets)
            loss = ce_loss + self.ordinal_loss_weight * ord_loss

        return ModelOutput(
            logits=logits,
            ordinal_logits=ordinal_logits,
            probs=probs,
            pooled_features=pooled_features,
            loss=loss,
        )
