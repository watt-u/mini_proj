from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from experiment_1.config import CLASS_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS_CSV = PROJECT_ROOT / "dataset" / "Data_Entry_2017_v2020.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data_exploration" / "outputs"

METADATA_COLUMNS = [
    "image_index",
    "finding_labels",
    "follow_up",
    "patient_id",
    "patient_age",
    "patient_sex",
    "view_position",
    "original_width",
    "original_height",
    "pixel_spacing_x",
    "pixel_spacing_y",
]


def parse_patient_age(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    if not digits:
        return None
    return int(digits)


def parse_labels(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [label.strip() for label in str(value).split("|") if label.strip()]


def load_metadata(labels_csv: Path) -> pd.DataFrame:
    frame = pd.read_csv(labels_csv, names=METADATA_COLUMNS, header=0)
    frame["patient_id"] = pd.to_numeric(frame["patient_id"], errors="coerce").astype("Int64")
    frame["follow_up"] = pd.to_numeric(frame["follow_up"], errors="coerce").astype("Int64")
    frame["patient_age_years"] = frame["patient_age"].map(parse_patient_age).astype("Int64")
    frame["patient_sex"] = frame["patient_sex"].fillna("Unknown").astype(str)
    frame["view_position"] = frame["view_position"].fillna("Unknown").astype(str)
    frame["original_width"] = pd.to_numeric(frame["original_width"], errors="coerce")
    frame["original_height"] = pd.to_numeric(frame["original_height"], errors="coerce")
    frame["pixel_spacing_x"] = pd.to_numeric(frame["pixel_spacing_x"], errors="coerce")
    frame["pixel_spacing_y"] = pd.to_numeric(frame["pixel_spacing_y"], errors="coerce")
    frame["label_list"] = frame["finding_labels"].map(parse_labels)
    frame["label_count"] = frame["label_list"].map(len)
    frame["is_multilabel"] = frame["label_count"] > 1
    for class_name in CLASS_NAMES:
        frame[class_name] = frame["label_list"].map(lambda labels: int(class_name in labels))
    return frame


def explode_labels(frame: pd.DataFrame) -> pd.DataFrame:
    exploded = frame[["image_index", "label_list"]].explode("label_list")
    return exploded.rename(columns={"label_list": "label"}).dropna(subset=["label"])


def ensure_output_dirs(output_root: Path) -> tuple[Path, Path]:
    summaries_dir = output_root / "summaries"
    charts_dir = output_root / "charts"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    return summaries_dir, charts_dir


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
