from __future__ import annotations

import numpy as np


def confusion_counts(labels: np.ndarray, predictions: np.ndarray) -> dict[str, int]:
    labels = labels.astype(int)
    predictions = predictions.astype(int)
    return {
        "tn": int(np.sum((labels == 0) & (predictions == 0))),
        "fp": int(np.sum((labels == 0) & (predictions == 1))),
        "fn": int(np.sum((labels == 1) & (predictions == 0))),
        "tp": int(np.sum((labels == 1) & (predictions == 1))),
    }


def precision_recall_f1(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    counts = confusion_counts(labels, predictions)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, **counts}


def auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = labels.astype(int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = 0.0
    for value in pos:
        greater += np.sum(value > neg) + 0.5 * np.sum(value == neg)
    return float(greater / (len(pos) * len(neg)))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = labels.astype(int)
    if labels.sum() == 0:
        return None
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    precisions = []
    tp = 0
    for rank, label in enumerate(sorted_labels, start=1):
        if label == 1:
            tp += 1
            precisions.append(tp / rank)
    return float(np.mean(precisions)) if precisions else None

