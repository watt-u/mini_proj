from __future__ import annotations

import json
from pathlib import Path

import modal

from experiment_2.train import build_arg_parser, run_training


APP_NAME = "experiment-2-train"
DATA_VOLUME_NAME = "nih-chestxray"
OUTPUT_VOLUME_NAME = "nih-training-outputs"
DATA_MOUNT_PATH = "/mnt/nih"
OUTPUT_MOUNT_PATH = "/mnt/out"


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
    .add_local_python_source("experiment_2")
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
        "shard_manifest": f"{DATA_MOUNT_PATH}/metadata/shard_manifest.csv",
        "output_dir": f"{OUTPUT_MOUNT_PATH}/experiment_2",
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


@app.function(
    image=image,
    gpu="L4",
    cpu=16,
    memory=16384,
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
