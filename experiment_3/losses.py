from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def compute_capped_pos_weight(train_frame: pd.DataFrame, max_pos_weight: float) -> torch.Tensor:
    labels = np.stack(train_frame["labels"].to_numpy())
    positives = labels.sum(axis=0)
    negatives = labels.shape[0] - positives
    raw_pos_weight = negatives / np.clip(positives, a_min=1.0, a_max=None)
    capped_pos_weight = np.clip(raw_pos_weight, a_min=1.0, a_max=max_pos_weight)
    return torch.tensor(capped_pos_weight, dtype=torch.float32)
