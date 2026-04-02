from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score


@dataclass
class ClassificationMetrics:
    qwk: float
    macro_f1: float
    accuracy: float
    adjacent_error_rate: float
    per_class_recall: list[float]
    confusion_matrix: list[list[int]]


def compute_classification_metrics_from_confusion_matrix(cm: np.ndarray) -> ClassificationMetrics:
    cm = np.asarray(cm, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Expected a square confusion matrix, got shape={cm.shape}")

    num_classes = cm.shape[0]
    total = float(cm.sum())
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    diagonal = np.diag(cm)

    recall = []
    f1_scores = []
    for class_index in range(num_classes):
        recall_denom = row_sums[class_index]
        precision_denom = col_sums[class_index]
        class_recall = 0.0 if recall_denom == 0 else float(diagonal[class_index] / recall_denom)
        class_precision = 0.0 if precision_denom == 0 else float(diagonal[class_index] / precision_denom)
        f1_denom = class_precision + class_recall
        class_f1 = 0.0 if f1_denom == 0 else float(2.0 * class_precision * class_recall / f1_denom)
        recall.append(class_recall)
        f1_scores.append(class_f1)

    accuracy = 0.0 if total == 0 else float(diagonal.sum() / total)
    adjacent_error_rate = 0.0
    if total > 0:
        adjacent_mask = np.abs(
            np.subtract.outer(np.arange(num_classes), np.arange(num_classes))
        ) == 1
        adjacent_error_rate = float(cm[adjacent_mask].sum() / total)

    qwk = 0.0
    if total > 0 and num_classes > 1:
        weights = (
            np.subtract.outer(np.arange(num_classes), np.arange(num_classes)) ** 2
        ) / float((num_classes - 1) ** 2)
        expected = np.outer(row_sums, col_sums) / total
        expected_weighted = float((weights * expected).sum())
        observed_weighted = float((weights * cm).sum())
        qwk = 1.0 if expected_weighted == 0 else float(1.0 - observed_weighted / expected_weighted)

    return ClassificationMetrics(
        qwk=qwk,
        macro_f1=float(np.mean(f1_scores)) if f1_scores else 0.0,
        accuracy=accuracy,
        adjacent_error_rate=adjacent_error_rate,
        per_class_recall=recall,
        confusion_matrix=cm.astype(int).tolist(),
    )


def compute_classification_metrics(labels: list[int], predictions: list[int], num_classes: int) -> ClassificationMetrics:
    labels_np = np.asarray(labels)
    predictions_np = np.asarray(predictions)
    cm = confusion_matrix(labels_np, predictions_np, labels=list(range(num_classes)))
    metrics = compute_classification_metrics_from_confusion_matrix(cm)
    # Keep sklearn-based values here so single-process behavior remains aligned with the previous implementation.
    metrics.qwk = float(cohen_kappa_score(labels_np, predictions_np, weights="quadratic"))
    metrics.macro_f1 = float(f1_score(labels_np, predictions_np, average="macro"))
    metrics.accuracy = float(accuracy_score(labels_np, predictions_np))
    metrics.adjacent_error_rate = float(np.mean((labels_np != predictions_np) & (np.abs(labels_np - predictions_np) == 1)))
    return metrics

def compute_classification_metrics_prev(labels: list[int], predictions: list[int], num_classes: int) -> ClassificationMetrics:
    '''
    计算分类指标的旧版实现，因为跨进程通信问题被弃用，但保留在这里以供参考和测试。
    新版实现直接从混淆矩阵计算指标
    '''    
    labels_np = np.asarray(labels)
    predictions_np = np.asarray(predictions)
    cm = confusion_matrix(labels_np, predictions_np, labels=list(range(num_classes)))
    recall = []
    for class_index in range(num_classes):
        denom = cm[class_index].sum() # True positives + False negatives for this class
        recall.append(0.0 if denom == 0 else float(cm[class_index, class_index] / denom))

    adjacent_error = np.mean((labels_np != predictions_np) & (np.abs(labels_np - predictions_np) == 1))
    return ClassificationMetrics(
        qwk=float(cohen_kappa_score(labels_np, predictions_np, weights="quadratic")),
        macro_f1=float(f1_score(labels_np, predictions_np, average="macro")),
        accuracy=float(accuracy_score(labels_np, predictions_np)),
        adjacent_error_rate=float(adjacent_error),
        per_class_recall=recall,
        confusion_matrix=cm.astype(int).tolist(),
    )
