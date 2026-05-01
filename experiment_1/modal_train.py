from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import modal

from experiment_1.train import build_arg_parser, run_training


APP_NAME = "experiment-1-train"
DATA_VOLUME_NAME = "nih-chestxray"
OUTPUT_VOLUME_NAME = "nih-training-outputs"
DATA_MOUNT_PATH = "/mnt/nih"
OUTPUT_MOUNT_PATH = "/mnt/out"
TMP_DATA_ROOT = "/tmp/nih_cache"
STAGE_PROGRESS_EVERY = 2000


app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=2.3.4",
        "pandas>=2.3.3",
        "pillow>=12.0.0",
        "scikit-learn>=1.7.2",
        "tensorboard>=2.20.0",
        "torch>=2.9.0",
        "torchvision>=0.24.0",
    )
    .add_local_python_source("experiment_1")
)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=False, version=2)
output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True, version=2)


def _build_config(
    run_name: str,
    image_size: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    num_workers: int,
    seed: int,
    pretrained: bool,
    max_train_samples: int,
    max_val_samples: int,
    max_test_samples: int,
    checkpoint_every: int,
    log_every_steps: int,
    amp: bool,
) -> dict[str, object]:
    return {
        "data_root": f"{DATA_MOUNT_PATH}/images",
        "labels_csv": f"{DATA_MOUNT_PATH}/metadata/Data_Entry_2017_v2020.csv",
        "output_dir": f"{OUTPUT_MOUNT_PATH}/experiment_1",
        "run_name": run_name,
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "num_workers": num_workers,
        "seed": seed,
        "pretrained": pretrained,
        "max_train_samples": max_train_samples,
        "max_val_samples": max_val_samples,
        "max_test_samples": max_test_samples,
        "checkpoint_every": checkpoint_every,
        "log_every_steps": log_every_steps,
        "amp": amp,
    }


def _stage_dataset_to_tmp() -> tuple[Path, Path]:
    source_images = Path(DATA_MOUNT_PATH) / "images"
    source_labels = Path(DATA_MOUNT_PATH) / "metadata" / "Data_Entry_2017_v2020.csv"

    staged_root = Path(TMP_DATA_ROOT)
    staged_images = staged_root / "images"
    staged_metadata = staged_root / "metadata"
    staged_labels = staged_metadata / source_labels.name

    started_at = time.time()
    print(json.dumps({"event": "dataset_stage_start", "source_images": str(source_images), "source_labels": str(source_labels)}, sort_keys=True))

    if staged_root.exists():
        shutil.rmtree(staged_root)

    staged_metadata.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(source_images.glob("*.png"))
    total_images = len(image_paths)
    staged_images.mkdir(parents=True, exist_ok=True)

    if total_images == 0:
        raise ValueError(f"No PNG images found under {source_images}")

    for index, image_path in enumerate(image_paths, start=1):
        shutil.copy2(image_path, staged_images / image_path.name)
        if index == 1 or index % STAGE_PROGRESS_EVERY == 0 or index == total_images:
            progress = round(index / total_images * 100, 2)
            print(
                json.dumps(
                    {
                        "event": "dataset_stage_progress",
                        "copied_images": index,
                        "total_images": total_images,
                        "progress_percent": progress,
                    },
                    sort_keys=True,
                )
            )

    shutil.copy2(source_labels, staged_labels)

    print(
        json.dumps(
            {
                "event": "dataset_stage_complete",
                "staged_images": str(staged_images),
                "staged_labels": str(staged_labels),
                "image_count": total_images,
                "duration_seconds": time.time() - started_at,
            },
            sort_keys=True,
        )
    )
    return staged_images, staged_labels


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32768,
    ephemeral_disk=1024 * 1024,
    timeout=60 * 60 * 8,
    volumes={DATA_MOUNT_PATH: data_volume, OUTPUT_MOUNT_PATH: output_volume},
)
def train_modal(config: dict[str, object]) -> dict[str, object]:
    parser = build_arg_parser()
    cli_args: list[str] = []
    for key, value in config.items():
        option = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                cli_args.append(option)
            continue
        cli_args.extend([option, str(value)])

    args = parser.parse_args(cli_args)
    staged_images, staged_labels = _stage_dataset_to_tmp()
    args.data_root = staged_images
    args.labels_csv = staged_labels

    def _after_epoch(epoch: int, run_dir: Path, epoch_summary: dict[str, object]) -> None:
        print(json.dumps({"epoch": epoch, "run_dir": str(run_dir), "val": epoch_summary["val"]}, sort_keys=True))
        output_volume.commit()

    result = run_training(args, after_epoch=_after_epoch)
    output_volume.commit()
    return result


@app.local_entrypoint()
def main(
    run_name: str = "",
    image_size: int = 224,
    batch_size: int = 32,
    epochs: int = 3,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    num_workers: int = 8,
    seed: int = 42,
    pretrained: bool = True,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    max_test_samples: int = 0,
    checkpoint_every: int = 1,
    log_every_steps: int = 50,
    amp: bool = True,
) -> None:
    config = _build_config(
        run_name=run_name,
        image_size=image_size,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_workers=num_workers,
        seed=seed,
        pretrained=pretrained,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
        checkpoint_every=checkpoint_every,
        log_every_steps=log_every_steps,
        amp=amp,
    )
    result = train_modal.remote(config)
    print(json.dumps(result, indent=2, sort_keys=True))
