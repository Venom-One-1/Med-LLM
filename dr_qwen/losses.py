from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def labels_to_ordinal(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    thresholds = torch.arange(1, num_classes, device=labels.device).unsqueeze(0)
    return (labels.unsqueeze(1) >= thresholds).float()


def effective_num_weights(class_counts: Sequence[int], beta: float = 0.9999) -> torch.Tensor:
    counts = torch.as_tensor(class_counts, dtype=torch.float32)
    weights = (1.0 - beta) / (1.0 - torch.pow(beta, counts).clamp_min(1e-12))
    weights = weights / weights.sum() * len(class_counts)
    return weights


def inverse_frequency_weights(class_counts: Sequence[int]) -> torch.Tensor:
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp_min(1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(class_counts)
    return weights


def build_class_weights(
    class_counts: Sequence[int],
    mode: str = "effective_num",
    effective_num_beta: float = 0.9999,
) -> torch.Tensor:
    if mode == "effective_num":
        return effective_num_weights(class_counts, beta=effective_num_beta)
    if mode == "inverse_frequency":
        return inverse_frequency_weights(class_counts)
    if mode == "none":
        return torch.ones(len(class_counts), dtype=torch.float32)
    raise ValueError(f"Unsupported class weight mode: {mode}")


def weighted_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.cross_entropy(logits, labels, weight=class_weights)


def ordinal_bce_loss(logits: torch.Tensor, ordinal_targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, ordinal_targets)
