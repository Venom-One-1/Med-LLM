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


def compute_classification_metrics(labels: list[int], predictions: list[int], num_classes: int) -> ClassificationMetrics:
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
