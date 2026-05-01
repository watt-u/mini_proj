from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def safe_macro_auroc(targets: np.ndarray, probabilities: np.ndarray) -> tuple[float | None, dict[str, float | None]]:
    per_class: dict[str, float | None] = {}
    valid_scores: list[float] = []

    for index, class_name in enumerate(targets.dtype.names or []):
        raise RuntimeError("Structured arrays are not supported")

    num_classes = targets.shape[1]
    for index in range(num_classes):
        class_targets = targets[:, index]
        class_probs = probabilities[:, index]
        if np.unique(class_targets).size < 2:
            per_class[str(index)] = None
            continue
        score = float(roc_auc_score(class_targets, class_probs))
        per_class[str(index)] = score
        valid_scores.append(score)

    macro = float(np.mean(valid_scores)) if valid_scores else None
    return macro, per_class


def safe_macro_auroc_with_names(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> tuple[float | None, dict[str, float | None]]:
    per_class: dict[str, float | None] = {}
    valid_scores: list[float] = []

    for index, class_name in enumerate(class_names):
        class_targets = targets[:, index]
        class_probs = probabilities[:, index]
        if np.unique(class_targets).size < 2:
            per_class[class_name] = None
            continue
        score = float(roc_auc_score(class_targets, class_probs))
        per_class[class_name] = score
        valid_scores.append(score)

    macro = float(np.mean(valid_scores)) if valid_scores else None
    return macro, per_class


def multilabel_f1(targets: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(np.int32)
    return {
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }
