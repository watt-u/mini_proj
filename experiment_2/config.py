from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_ROOT = PROJECT_ROOT / "dataset" / "images"
DEFAULT_LABELS_CSV = PROJECT_ROOT / "dataset" / "Data_Entry_2017_v2020.csv"
DEFAULT_SHARD_MANIFEST = PROJECT_ROOT / "dataset" / "shard_manifest.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiment_2" / "outputs"

CLASS_NAMES = [
    "No Finding",
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]


@dataclass(frozen=True)
class ExperimentConfig:
    image_root: Path = DEFAULT_IMAGE_ROOT
    labels_csv: Path = DEFAULT_LABELS_CSV
    shard_manifest: Path | None = DEFAULT_SHARD_MANIFEST
    output_dir: Path = DEFAULT_OUTPUT_DIR
    image_size: int = 224
    batch_size: int = 8
    epochs: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    train_fraction: float = 0.8
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = 42
    num_workers: int = 0
    pretrained: bool = False
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
