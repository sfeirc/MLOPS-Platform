from __future__ import annotations

from typing import Any

import numpy as np


def binary_metrics(
    target: np.ndarray,
    probability: np.ndarray,
    groups: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    target = target.astype(int)
    prediction = (probability >= threshold).astype(int)
    tp = int(((prediction == 1) & (target == 1)).sum())
    fp = int(((prediction == 1) & (target == 0)).sum())
    tn = int(((prediction == 0) & (target == 0)).sum())
    fn = int(((prediction == 0) & (target == 1)).sum())
    result: dict[str, Any] = {
        "rows": int(len(target)),
        "positive_rate": float(target.mean()),
        "predicted_positive_rate": float(prediction.mean()),
        "decision_threshold": threshold,
        "pr_auc": pr_auc(target, probability),
        "accuracy": float((prediction == target).mean()),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }
    if groups is not None:
        group_tpr: dict[str, float] = {}
        for group in sorted(set(groups.astype(str))):
            mask = groups.astype(str) == group
            positives = (target[mask] == 1).sum()
            if positives:
                group_tpr[group] = float(
                    ((prediction[mask] == 1) & (target[mask] == 1)).sum() / positives
                )
        result["fairness"] = {
            "attribute": "region",
            "group_true_positive_rates": group_tpr,
            "tpr_gap": max(group_tpr.values()) - min(group_tpr.values()) if group_tpr else 0.0,
        }
    return result


def pr_auc(target: np.ndarray, probability: np.ndarray) -> float:
    """Step-integrated area under precision-recall curve, ordered by score."""
    order = np.argsort(-probability, kind="stable")
    sorted_target = target[order].astype(int)
    positives = int(sorted_target.sum())
    if positives == 0:
        return 0.0
    tp = np.cumsum(sorted_target)
    fp = np.cumsum(1 - sorted_target)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    previous_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - previous_recall) * precision))


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0
