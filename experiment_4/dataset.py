from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from experiment_4.config import CLASS_NAMES
from experiment_4.losses import compute_capped_pos_weight
from experiment_4.shards import ShardArchiveCache
from experiment_4.transforms import DEFAULT_GRAYSCALE_MEAN, DEFAULT_GRAYSCALE_STD, build_eval_transform, build_train_transform


@dataclass(frozen=True)
class DatasetBundle:
    train_dataset: Dataset
    val_dataset: Dataset
    test_dataset: Dataset
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame
    pos_weight: torch.Tensor
    data_mode: str
    normalization_mean: list[float]
    normalization_std: list[float]


def _build_label_vector(label_string: str) -> np.ndarray:
    label_names = [label.strip() for label in label_string.split("|") if label.strip() and label.strip() != "No Finding"]
    return np.array([1.0 if name in label_names else 0.0 for name in CLASS_NAMES], dtype=np.float32)


def load_loose_metadata(labels_csv: Path, image_root: Path) -> pd.DataFrame:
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

            records.append(
                {
                    "image_index": image_index,
                    "image_path": str(image_path),
                    "finding_labels": row[1],
                    "patient_id": int(row[3]),
                    "patient_age": row[4],
                    "patient_sex": row[5],
                    "view_position": row[6],
                    "labels": _build_label_vector(row[1]),
                }
            )

    if not records:
        raise ValueError(f"No matching images were found under {image_root} for labels file {labels_csv}")

    return pd.DataFrame.from_records(records)


def load_shard_metadata(shard_manifest: Path) -> pd.DataFrame:
    frame = pd.read_csv(shard_manifest)
    required_columns = {
        "image_index",
        "finding_labels",
        "patient_id",
        "patient_age",
        "patient_sex",
        "view_position",
        "shard_path",
        "member_name",
    }
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Shard manifest {shard_manifest} is missing columns: {missing_columns}")

    volume_root = shard_manifest.parent.parent
    frame = frame.copy()
    frame["patient_id"] = pd.to_numeric(frame["patient_id"], errors="raise").astype(int)
    frame["shard_path"] = frame["shard_path"].map(
        lambda value: str(Path(value).resolve()) if Path(value).is_absolute() else str((volume_root / str(value)).resolve())
    )
    frame["labels"] = frame["finding_labels"].map(_build_label_vector)

    if frame.empty:
        raise ValueError(f"Shard manifest {shard_manifest} did not contain any rows")

    return frame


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


def _open_image(row: pd.Series, archive_cache: ShardArchiveCache | None = None) -> Image.Image:
    if "shard_path" in row and pd.notna(row["shard_path"]):
        if archive_cache is None:
            raise ValueError("archive_cache is required for shard-backed rows")
        return archive_cache.open_image(Path(row["shard_path"]), str(row["member_name"]))
    return Image.open(Path(row["image_path"]))


def compute_normalization_stats(train_frame: pd.DataFrame, sample_size: int, seed: int) -> tuple[list[float], list[float]]:
    if train_frame.empty:
        return [DEFAULT_GRAYSCALE_MEAN], [DEFAULT_GRAYSCALE_STD]

    sample_n = min(len(train_frame), sample_size)
    sample_frame = train_frame if sample_n == len(train_frame) else train_frame.sample(n=sample_n, random_state=seed)
    archive_cache = ShardArchiveCache()
    total_pixels = 0
    pixel_sum = 0.0
    pixel_sum_sq = 0.0

    try:
        for _, row in sample_frame.iterrows():
            with _open_image(row, archive_cache=archive_cache) as image:
                array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
            total_pixels += int(array.size)
            pixel_sum += float(array.sum())
            pixel_sum_sq += float(np.square(array).sum())
    finally:
        archive_cache.close()

    if total_pixels <= 0:
        return [DEFAULT_GRAYSCALE_MEAN], [DEFAULT_GRAYSCALE_STD]

    mean = pixel_sum / total_pixels
    variance = max((pixel_sum_sq / total_pixels) - (mean * mean), 1e-6)
    std = variance ** 0.5
    return [mean], [std]


class NihChestXrayDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.archive_cache = ShardArchiveCache()

    def __len__(self) -> int:
        return len(self.frame)

    def __del__(self) -> None:
        self.archive_cache.close()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        image = _open_image(row, archive_cache=self.archive_cache)
        with image:
            tensor = self.transform(image.convert("L"))
        labels = torch.tensor(row["labels"], dtype=torch.float32)
        return tensor, labels


def create_datasets(
    image_size: int,
    train_fraction: float,
    val_fraction: float,
    seed: int,
    labels_csv: Path | None = None,
    image_root: Path | None = None,
    shard_manifest: Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    max_pos_weight: float = 20.0,
    normalization_sample_size: int = 1024,
) -> DatasetBundle:
    if shard_manifest is not None:
        frame = load_shard_metadata(shard_manifest=shard_manifest)
        data_mode = "shard"
    elif labels_csv is not None and image_root is not None:
        frame = load_loose_metadata(labels_csv=labels_csv, image_root=image_root)
        data_mode = "loose"
    else:
        raise ValueError("Provide shard_manifest for tar-backed training or labels_csv with image_root for loose files")

    train_frame, val_frame, test_frame = _group_split(
        frame,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        seed=seed,
    )

    train_frame = _limit_frame(train_frame, max_train_samples, seed)
    val_frame = _limit_frame(val_frame, max_val_samples, seed + 1)
    test_frame = _limit_frame(test_frame, max_test_samples, seed + 2)

    normalization_mean, normalization_std = compute_normalization_stats(
        train_frame=train_frame,
        sample_size=normalization_sample_size,
        seed=seed,
    )
    train_transform = build_train_transform(image_size=image_size, mean=normalization_mean, std=normalization_std)
    eval_transform = build_eval_transform(image_size=image_size, mean=normalization_mean, std=normalization_std)

    return DatasetBundle(
        train_dataset=NihChestXrayDataset(train_frame, transform=train_transform),
        val_dataset=NihChestXrayDataset(val_frame, transform=eval_transform),
        test_dataset=NihChestXrayDataset(test_frame, transform=eval_transform),
        train_frame=train_frame,
        val_frame=val_frame,
        test_frame=test_frame,
        pos_weight=compute_capped_pos_weight(train_frame, max_pos_weight=max_pos_weight),
        data_mode=data_mode,
        normalization_mean=normalization_mean,
        normalization_std=normalization_std,
    )
