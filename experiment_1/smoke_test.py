from __future__ import annotations

import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiment_1.config import CLASS_NAMES, DEFAULT_IMAGE_ROOT, DEFAULT_LABELS_CSV
from experiment_1.dataset import create_datasets
from experiment_1.model import build_model


def main() -> None:
    bundle = create_datasets(
        labels_csv=DEFAULT_LABELS_CSV,
        image_root=DEFAULT_IMAGE_ROOT,
        image_size=224,
        train_fraction=0.8,
        val_fraction=0.1,
        seed=42,
        max_train_samples=32,
        max_val_samples=16,
        max_test_samples=16,
    )
    loader = DataLoader(bundle.train_dataset, batch_size=4, shuffle=True, num_workers=0)
    inputs, targets = next(iter(loader))

    model = build_model(num_classes=len(CLASS_NAMES), pretrained=False)
    criterion = nn.BCEWithLogitsLoss(pos_weight=bundle.pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    logits = model(inputs)
    loss = criterion(logits, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    summary = {
        "input_shape": list(inputs.shape),
        "target_shape": list(targets.shape),
        "logit_shape": list(logits.shape),
        "loss": float(loss.item()),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
