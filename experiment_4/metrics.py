from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def safe_macro_auroc_with_names(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> tuple[float | None, dict[str, float | None]]:
    per_class: dict[str, float | None] = {}
    aurocs: list[float] = []
    for index, class_name in enumerate(class_names):
        class_targets = targets[:, index]
        class_probs = probabilities[:, index]
        if np.unique(class_targets).size < 2:
            per_class[class_name] = None
            continue
        score = float(roc_auc_score(class_targets, class_probs))
        per_class[class_name] = score
        aurocs.append(score)
    return (float(np.mean(aurocs)) if aurocs else None), per_class


def safe_macro_auprc_with_names(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> tuple[float | None, dict[str, float | None]]:
    per_class: dict[str, float | None] = {}
    average_precisions: list[float] = []
    for index, class_name in enumerate(class_names):
        class_targets = targets[:, index]
        class_probs = probabilities[:, index]
        if np.sum(class_targets) <= 0:
            per_class[class_name] = None
            continue
        score = float(average_precision_score(class_targets, class_probs))
        per_class[class_name] = score
        average_precisions.append(score)
    return (float(np.mean(average_precisions)) if average_precisions else None), per_class


def _resolve_thresholds(thresholds: float | list[float] | np.ndarray, num_classes: int) -> np.ndarray:
    if np.isscalar(thresholds):
        return np.full(num_classes, float(thresholds), dtype=np.float32)
    resolved = np.asarray(thresholds, dtype=np.float32)
    if resolved.shape != (num_classes,):
        raise ValueError(f"Expected {num_classes} thresholds, got shape {resolved.shape}")
    return resolved


def multilabel_f1(
    targets: np.ndarray,
    probabilities: np.ndarray,
    thresholds: float | list[float] | np.ndarray = 0.5,
) -> dict[str, float]:
    resolved_thresholds = _resolve_thresholds(thresholds, targets.shape[1])
    predictions = (probabilities >= resolved_thresholds.reshape(1, -1)).astype(np.int64)
    return {
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }


def tune_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    threshold_steps: int = 19,
) -> dict[str, object]:
    candidate_thresholds = np.linspace(0.05, 0.95, num=max(threshold_steps, 2), dtype=np.float32)
    thresholds: list[float] = []
    per_class_thresholds: dict[str, float] = {}
    per_class_f1: dict[str, float] = {}

    for index, class_name in enumerate(class_names):
        class_targets = targets[:, index]
        class_probabilities = probabilities[:, index]
        best_threshold = 0.5
        best_score = -1.0

        for threshold in candidate_thresholds:
            predictions = (class_probabilities >= threshold).astype(np.int64)
            score = float(f1_score(class_targets, predictions, zero_division=0))
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)

        thresholds.append(best_threshold)
        per_class_thresholds[class_name] = best_threshold
        per_class_f1[class_name] = best_score

    tuned_f1 = multilabel_f1(targets, probabilities, thresholds=thresholds)
    return {
        "thresholds": thresholds,
        "per_class_thresholds": per_class_thresholds,
        "per_class_f1": per_class_f1,
        "macro_f1": tuned_f1["macro_f1"],
        "micro_f1": tuned_f1["micro_f1"],
    }
