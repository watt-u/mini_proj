from __future__ import annotations

import csv
import json
import tarfile
import tempfile
from argparse import Namespace
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from experiment_3.config import CLASS_NAMES
from experiment_3.dataset import create_datasets
from experiment_3.gradcam import generate_gradcam_summary
from experiment_3.model import build_model
from experiment_3.shards import build_image_uri


def _write_png(array: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(array.astype(np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def _create_synthetic_shards(root: Path) -> Path:
    metadata_dir = root / "metadata"
    shards_dir = root / "shards"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    labels = ["No Finding", "Effusion", "Atelectasis", "Pneumothorax"]
    for shard_index in range(2):
        shard_path = shards_dir / f"images-{shard_index:06d}.tar"
        with tarfile.open(shard_path, mode="w") as archive:
            for item_index in range(6):
                global_index = shard_index * 6 + item_index
                image_index = f"synthetic_{global_index:03d}.png"
                label = labels[global_index % len(labels)]
                image_array = np.full((48, 48), fill_value=12 * (global_index + 1), dtype=np.uint8)
                payload = _write_png(image_array)
                tar_info = tarfile.TarInfo(name=image_index)
                tar_info.size = len(payload)
                archive.addfile(tar_info, BytesIO(payload))
                rows.append(
                    {
                        "image_index": image_index,
                        "image_path": build_image_uri(f"shards/{shard_path.name}", image_index),
                        "finding_labels": label,
                        "finding_labels_list": label,
                        "follow_up": 0,
                        "patient_id": global_index + 1,
                        "patient_age": 40 + global_index,
                        "patient_sex": "F" if global_index % 2 == 0 else "M",
                        "view_position": "PA",
                        "original_width": 48,
                        "original_height": 48,
                        "pixel_spacing_x": 0.143,
                        "pixel_spacing_y": 0.143,
                        "shard_path": f"shards/{shard_path.name}",
                        "member_name": image_index,
                    }
                )

    manifest_path = metadata_dir / "shard_manifest.csv"
    with manifest_path.open("w", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        manifest_path = _create_synthetic_shards(root)
        bundle = create_datasets(
            shard_manifest=manifest_path,
            image_size=128,
            train_fraction=0.5,
            val_fraction=0.25,
            seed=42,
            max_train_samples=6,
            max_val_samples=3,
            max_test_samples=3,
            normalization_sample_size=6,
        )
        loader = DataLoader(bundle.train_dataset, batch_size=2, shuffle=True, num_workers=0)
        inputs, targets = next(iter(loader))

        model = build_model(backbone="resnet18", num_classes=len(CLASS_NAMES), pretrained=False)
        criterion = nn.BCEWithLogitsLoss(pos_weight=bundle.pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        logits = model(inputs)
        loss = criterion(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        run_name = "synthetic_gradcam"
        output_dir = root / "outputs"
        run_dir = output_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps(
                {
                    "backbone": "resnet18",
                    "image_size": 128,
                    "pretrained": False,
                    "seed": 42,
                    "shard_manifest": str(manifest_path),
                    "normalization_sample_size": 6,
                    "max_pos_weight": 20.0,
                },
                indent=2,
                sort_keys=True,
            )
        )
        torch.save({"model_state_dict": model.state_dict()}, run_dir / "best_model.pt")

        gradcam_summary = generate_gradcam_summary(
            Namespace(
                run_name=run_name,
                output_dir=output_dir,
                checkpoint=None,
                split="test",
                sample_index=0,
                sample_seed=42,
                positive_only=True,
                label="",
                label_index=None,
                top_k=3,
                data_root=None,
                labels_csv=None,
                shard_manifest=None,
                device="cpu",
            )
        )
        visualization_path = Path(str(gradcam_summary["visualization_path"]))
        summary_path = Path(str(gradcam_summary["summary_path"]))
        if not visualization_path.exists():
            raise FileNotFoundError(f"Expected Grad-CAM visualization at {visualization_path}")
        if not summary_path.exists():
            raise FileNotFoundError(f"Expected Grad-CAM summary at {summary_path}")

        summary = {
            "data_mode": bundle.data_mode,
            "gradcam_summary_path": str(summary_path),
            "gradcam_visualization_path": str(visualization_path),
            "input_shape": list(inputs.shape),
            "target_shape": list(targets.shape),
            "logit_shape": list(logits.shape),
            "loss": float(loss.item()),
            "train_size": len(bundle.train_dataset),
            "val_size": len(bundle.val_dataset),
            "test_size": len(bundle.test_dataset),
            "normalization_mean": bundle.normalization_mean,
            "normalization_std": bundle.normalization_std,
        }
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
