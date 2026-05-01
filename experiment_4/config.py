from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_ROOT = PROJECT_ROOT / "dataset" / "images"
DEFAULT_LABELS_CSV = PROJECT_ROOT / "dataset" / "Data_Entry_2017_v2020.csv"
DEFAULT_SHARD_MANIFEST = PROJECT_ROOT / "dataset" / "shard_manifest.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiment_4" / "outputs"

CLASS_NAMES = [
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
    backbone: str = "convnext_base"
    image_size: int = 320
    batch_size: int = 128
    epochs: int = 12
    learning_rate: float = 1e-4
    backbone_learning_rate: float = 2e-5
    weight_decay: float = 1e-4
    train_fraction: float = 0.8
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = 42
    num_workers: int = 16
    pretrained: bool = True
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    max_pos_weight: float = 20.0
    normalization_sample_size: int = 1024
    warmup_epochs: int = 1
    early_stopping_patience: int = 3
    threshold_steps: int = 19
    asym_gamma_neg: float = 4.0
    asym_gamma_pos: float = 1.0
    asym_clip: float = 0.05
