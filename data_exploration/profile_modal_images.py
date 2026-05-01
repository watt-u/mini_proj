from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import modal
import numpy as np
import pandas as pd
from PIL import Image

from data_exploration.common import CLASS_NAMES, load_metadata, parse_labels, write_json
from experiment_2.shards import ShardArchiveCache


APP_NAME = "data-exploration-profile"
DATA_VOLUME_NAME = "nih-chestxray"
OUTPUT_VOLUME_NAME = "nih-data-exploration-outputs"
DATA_MOUNT_PATH = "/mnt/nih"
OUTPUT_MOUNT_PATH = "/mnt/out"


app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=2.3.4", "pandas>=2.3.3", "pillow>=12.0.0")
    .add_local_python_source("data_exploration", "experiment_1", "experiment_2")
)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=False, version=2)
output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True, version=2)


def _build_output_dir(output_subdir: str) -> Path:
    if output_subdir:
        return Path(OUTPUT_MOUNT_PATH) / "data_exploration" / output_subdir
    timestamp = datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")
    return Path(OUTPUT_MOUNT_PATH) / "data_exploration" / timestamp


@app.function(
    image=image,
    timeout=60 * 60,
    volumes={DATA_MOUNT_PATH: data_volume, OUTPUT_MOUNT_PATH: output_volume},
)
def profile_images(sample_size: int = 1024, seed: int = 42, output_subdir: str = "") -> dict[str, object]:
    labels_csv = Path(DATA_MOUNT_PATH) / "metadata" / "Data_Entry_2017_v2020.csv"
    image_root = Path(DATA_MOUNT_PATH) / "images"
    shard_manifest = Path(DATA_MOUNT_PATH) / "metadata" / "shard_manifest.csv"
    output_dir = _build_output_dir(output_subdir)
    output_dir.mkdir(parents=True, exist_ok=True)

    archive_cache = ShardArchiveCache()
    if shard_manifest.exists():
        frame = pd.read_csv(shard_manifest)
        frame["label_list"] = frame["finding_labels"].map(parse_labels)
        frame["has_image"] = True
        matched_frame = frame.reset_index(drop=True)
        image_paths = sorted((Path(DATA_MOUNT_PATH) / "shards").glob("images-*.tar"))
        image_name_set = set(matched_frame["image_index"])
        storage_root = Path(DATA_MOUNT_PATH) / "shards"
    else:
        frame = load_metadata(labels_csv)
        image_paths = sorted(image_root.glob("*.png"))
        image_name_set = {path.name for path in image_paths}
        frame["has_image"] = frame["image_index"].isin(image_name_set)
        matched_frame = frame[frame["has_image"]].reset_index(drop=True)
        storage_root = image_root

    sample_n = min(sample_size, len(matched_frame))
    sampled = matched_frame.sample(n=sample_n, random_state=seed) if sample_n else matched_frame.head(0)

    metrics: list[dict[str, object]] = []
    try:
        for _, row in sampled.iterrows():
            if "shard_path" in row and pd.notna(row["shard_path"]):
                image_file = archive_cache.open_image(Path(DATA_MOUNT_PATH) / str(row["shard_path"]), str(row["member_name"]))
            else:
                image_file = Image.open(image_root / row["image_index"])

            with image_file:
                image_array = np.asarray(image_file.convert("L"), dtype=np.float32)
            metrics.append(
                {
                    "image_index": row["image_index"],
                    "width": int(image_array.shape[1]),
                    "height": int(image_array.shape[0]),
                    "pixel_mean": float(image_array.mean()),
                    "pixel_std": float(image_array.std()),
                    "pixel_min": int(image_array.min()),
                    "pixel_max": int(image_array.max()),
                }
            )
    finally:
        archive_cache.close()

    metrics_frame = pd.DataFrame(metrics)
    shape_summary = (
        metrics_frame.groupby(["width", "height"]).size().rename("image_count").reset_index().sort_values("image_count", ascending=False)
        if not metrics_frame.empty
        else pd.DataFrame(columns=["width", "height", "image_count"])
    )
    if not shape_summary.empty:
        shape_summary["image_pct"] = shape_summary["image_count"] / len(metrics_frame)

    representatives: list[dict[str, object]] = []
    exploded = matched_frame[["image_index", "patient_id", "patient_sex", "view_position", "label_list"]].explode("label_list")
    exploded = exploded.rename(columns={"label_list": "label"}).dropna(subset=["label"])
    for label in CLASS_NAMES:
        label_rows = exploded[exploded["label"] == label]
        if label_rows.empty:
            continue
        selected = label_rows.iloc[0]
        representatives.append(
            {
                "label": label,
                "image_index": selected["image_index"],
                "image_path": selected.get("image_path", f"{DATA_MOUNT_PATH}/images/{selected['image_index']}"),
                "patient_id": int(selected["patient_id"]),
                "patient_sex": selected["patient_sex"],
                "view_position": selected["view_position"],
            }
        )

    inventory = {
        "labels_csv": str(labels_csv),
        "image_root": str(storage_root),
        "total_metadata_rows": int(len(frame)),
        "images_on_volume": int(len(image_paths)),
        "matched_rows": int(len(matched_frame)),
        "metadata_without_image": int((~frame["has_image"]).sum()),
        "images_without_metadata": int(len(image_name_set - set(frame["image_index"]))),
        "sample_size_requested": int(sample_size),
        "sample_size_used": int(sample_n),
        "sample_seed": int(seed),
        "output_dir": str(output_dir),
    }
    pixel_summary = {
        "sample_size": int(len(metrics_frame)),
        "mean_of_image_means": float(metrics_frame["pixel_mean"].mean()) if not metrics_frame.empty else None,
        "std_of_image_means": float(metrics_frame["pixel_mean"].std()) if len(metrics_frame) > 1 else None,
        "mean_of_image_stds": float(metrics_frame["pixel_std"].mean()) if not metrics_frame.empty else None,
        "global_pixel_min": int(metrics_frame["pixel_min"].min()) if not metrics_frame.empty else None,
        "global_pixel_max": int(metrics_frame["pixel_max"].max()) if not metrics_frame.empty else None,
    }

    write_json(output_dir / "image_inventory.json", inventory)
    write_json(output_dir / "pixel_summary.json", pixel_summary)
    shape_summary.to_csv(output_dir / "image_shape_summary.csv", index=False)
    pd.DataFrame(representatives).to_csv(output_dir / "sample_images.csv", index=False)
    metrics_frame.to_csv(output_dir / "sampled_image_metrics.csv", index=False)
    output_volume.commit()

    result = {**inventory, **pixel_summary}
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


@app.local_entrypoint()
def main(sample_size: int = 1024, seed: int = 42, output_subdir: str = "") -> None:
    result = profile_images.remote(sample_size=sample_size, seed=seed, output_subdir=output_subdir)
    print(json.dumps(result, indent=2, sort_keys=True))
