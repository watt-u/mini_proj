from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn


def compute_capped_pos_weight(train_frame: pd.DataFrame, max_pos_weight: float) -> torch.Tensor:
    labels = np.stack(train_frame["labels"].to_numpy())
    positives = labels.sum(axis=0)
    negatives = labels.shape[0] - positives
    raw_pos_weight = negatives / np.clip(positives, a_min=1.0, a_max=None)
    capped_pos_weight = np.clip(raw_pos_weight, a_min=1.0, a_max=max_pos_weight)
    return torch.tensor(capped_pos_weight, dtype=torch.float32)


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 1.0, clip: float = 0.05, eps: float = 1e-8) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = torch.sigmoid(logits)
        positive_probabilities = probabilities
        negative_probabilities = 1.0 - probabilities

        if self.clip > 0.0:
            negative_probabilities = torch.clamp(negative_probabilities + self.clip, max=1.0)

        positive_loss = targets * torch.log(torch.clamp(positive_probabilities, min=self.eps))
        negative_loss = (1.0 - targets) * torch.log(torch.clamp(negative_probabilities, min=self.eps))

        positive_weights = torch.pow(1.0 - positive_probabilities, self.gamma_pos)
        negative_weights = torch.pow(probabilities, self.gamma_neg)
        loss = -(positive_weights * positive_loss + negative_weights * negative_loss)
        return loss.mean()
