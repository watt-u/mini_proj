from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset
from torchvision import transforms

from experiment_1.config import CLASS_NAMES


@dataclass(frozen=True)
class DatasetBundle:
    train_dataset: Dataset
    val_dataset: Dataset
    test_dataset: Dataset
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame
    pos_weight: torch.Tensor


def load_metadata(labels_csv: Path, image_root: Path) -> pd.DataFrame:
    image_paths = {path.name: path for path in image_root.glob("*.png")}
    records: list[dict[str, object]] = []

    with labels_csv.open(newline="") as csv_file:
        reader = csv.reader(csv_file)
        next(reader, None)
        for row in reader:
            if len(row) < 11:
                continue
            image_index = row[0]
            image_path = image_paths.get(image_index)
            if image_path is None:
                continue

            label_names = [label.strip() for label in row[1].split("|") if label.strip()]
            label_vector = np.array([1.0 if name in label_names else 0.0 for name in CLASS_NAMES], dtype=np.float32)
            records.append(
                {
                    "image_index": image_index,
                    "image_path": str(image_path),
                    "finding_labels": row[1],
                    "patient_id": int(row[3]),
                    "patient_age": row[4],
                    "patient_sex": row[5],
                    "view_position": row[6],
                    "labels": label_vector,
                }
            )

    if not records:
        raise ValueError(f"No matching images were found under {image_root} for labels file {labels_csv}")

    return pd.DataFrame.from_records(records)


def _group_split(frame: pd.DataFrame, train_fraction: float, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    if train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction + val_fraction must be less than 1")

    groups = frame["patient_id"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=seed)
    train_idx, holdout_idx = next(splitter.split(frame, groups=groups))

    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    holdout_frame = frame.iloc[holdout_idx].reset_index(drop=True)
    holdout_groups = holdout_frame["patient_id"].to_numpy()

    holdout_train_size = val_fraction / (1.0 - train_fraction)
    holdout_splitter = GroupShuffleSplit(n_splits=1, train_size=holdout_train_size, random_state=seed)
    val_idx, test_idx = next(holdout_splitter.split(holdout_frame, groups=holdout_groups))

    val_frame = holdout_frame.iloc[val_idx].reset_index(drop=True)
    test_frame = holdout_frame.iloc[test_idx].reset_index(drop=True)
    return train_frame, val_frame, test_frame


def _limit_frame(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if limit is None or limit <= 0 or len(frame) <= limit:
        return frame.reset_index(drop=True)
    random_state = np.random.default_rng(seed)
    indices = random_state.choice(len(frame), size=limit, replace=False)
    return frame.iloc[np.sort(indices)].reset_index(drop=True)


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    transform_steps: list[object] = [transforms.Resize((image_size, image_size))]
    if train:
        transform_steps.append(transforms.RandomHorizontalFlip(p=0.5))
    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Lambda(lambda tensor: tensor.repeat(3, 1, 1)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(transform_steps)


class NihChestXrayDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_size: int, train: bool):
        self.frame = frame.reset_index(drop=True)
        self.transform = build_transforms(image_size=image_size, train=train)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        image_path = Path(row["image_path"])
        with Image.open(image_path) as image:
            image = image.convert("L")
            tensor = self.transform(image)
        labels = torch.tensor(row["labels"], dtype=torch.float32)
        return tensor, labels


def compute_pos_weight(train_frame: pd.DataFrame) -> torch.Tensor:
    labels = np.stack(train_frame["labels"].to_numpy())
    positives = labels.sum(axis=0)
    negatives = labels.shape[0] - positives
    pos_weight = negatives / np.clip(positives, a_min=1.0, a_max=None)
    return torch.tensor(pos_weight, dtype=torch.float32)


def create_datasets(
    labels_csv: Path,
    image_root: Path,
    image_size: int,
    train_fraction: float,
    val_fraction: float,
    seed: int,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> DatasetBundle:
    frame = load_metadata(labels_csv=labels_csv, image_root=image_root)
    train_frame, val_frame, test_frame = _group_split(
        frame,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        seed=seed,
    )

    train_frame = _limit_frame(train_frame, max_train_samples, seed)
    val_frame = _limit_frame(val_frame, max_val_samples, seed + 1)
    test_frame = _limit_frame(test_frame, max_test_samples, seed + 2)

    return DatasetBundle(
        train_dataset=NihChestXrayDataset(train_frame, image_size=image_size, train=True),
        val_dataset=NihChestXrayDataset(val_frame, image_size=image_size, train=False),
        test_dataset=NihChestXrayDataset(test_frame, image_size=image_size, train=False),
        train_frame=train_frame,
        val_frame=val_frame,
        test_frame=test_frame,
        pos_weight=compute_pos_weight(train_frame),
    )
