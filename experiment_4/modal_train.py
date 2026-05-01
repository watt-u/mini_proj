from __future__ import annotations

import json
import threading
from pathlib import Path

import modal

from experiment_4.config import DEFAULT_OUTPUT_DIR
from experiment_4.sync_outputs import DEFAULT_SYNC_INTERVAL_SECONDS, poll_run_outputs, sync_run_outputs
from experiment_4.train import build_arg_parser, resolve_run_name, run_training


DEFAULT_SYNC_LOCAL = True


APP_NAME = "experiment-4-train"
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
    .add_local_python_source("experiment_4")
)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=False, version=2)
output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True, version=2)


def _build_config(
    run_name: str,
    backbone: str,
    image_size: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    backbone_learning_rate: float,
    weight_decay: float,
    num_workers: int,
    seed: int,
    pretrained: bool,
    max_train_samples: int,
    max_val_samples: int,
    max_test_samples: int,
    max_pos_weight: float,
    normalization_sample_size: int,
    checkpoint_every: int,
    log_every_steps: int,
    amp: bool,
    warmup_epochs: int,
    early_stopping_patience: int,
    threshold_steps: int,
    asym_gamma_neg: float,
    asym_gamma_pos: float,
    asym_clip: float,
    resume_from: str,
) -> dict[str, object]:
    config: dict[str, object] = {
        "shard_manifest": f"{DATA_MOUNT_PATH}/metadata/shard_manifest.csv",
        "output_dir": f"{OUTPUT_MOUNT_PATH}/experiment_4",
        "run_name": run_name,
        "backbone": backbone,
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "backbone_learning_rate": backbone_learning_rate,
        "weight_decay": weight_decay,
        "num_workers": num_workers,
        "seed": seed,
        "pretrained": pretrained,
        "max_train_samples": max_train_samples,
        "max_val_samples": max_val_samples,
        "max_test_samples": max_test_samples,
        "max_pos_weight": max_pos_weight,
        "normalization_sample_size": normalization_sample_size,
        "checkpoint_every": checkpoint_every,
        "log_every_steps": log_every_steps,
        "amp": amp,
        "warmup_epochs": warmup_epochs,
        "early_stopping_patience": early_stopping_patience,
        "threshold_steps": threshold_steps,
        "asym_gamma_neg": asym_gamma_neg,
        "asym_gamma_pos": asym_gamma_pos,
        "asym_clip": asym_clip,
    }
    if resume_from:
        config["resume_from"] = resume_from
    return config


@app.function(
    image=image,
    gpu="A100",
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
    backbone: str = "convnext_base",
    image_size: int = 320,
    batch_size: int = 32,
    epochs: int = 12,
    learning_rate: float = 1e-4,
    backbone_learning_rate: float = 2e-5,
    weight_decay: float = 1e-4,
    num_workers: int = 8,
    seed: int = 42,
    pretrained: bool = True,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    max_test_samples: int = 0,
    max_pos_weight: float = 20.0,
    normalization_sample_size: int = 1024,
    checkpoint_every: int = 1,
    log_every_steps: int = 50,
    amp: bool = True,
    warmup_epochs: int = 1,
    early_stopping_patience: int = 3,
    threshold_steps: int = 19,
    asym_gamma_neg: float = 4.0,
    asym_gamma_pos: float = 1.0,
    asym_clip: float = 0.05,
    resume_from: str = "",
    sync_local: bool = DEFAULT_SYNC_LOCAL,
    sync_interval_seconds: float = DEFAULT_SYNC_INTERVAL_SECONDS,
) -> None:
    resolved_run_name = resolve_run_name(run_name)
    config = _build_config(
        run_name=resolved_run_name,
        backbone=backbone,
        image_size=image_size,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        backbone_learning_rate=backbone_learning_rate,
        weight_decay=weight_decay,
        num_workers=num_workers,
        seed=seed,
        pretrained=pretrained,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
        max_pos_weight=max_pos_weight,
        normalization_sample_size=normalization_sample_size,
        checkpoint_every=checkpoint_every,
        log_every_steps=log_every_steps,
        amp=amp,
        warmup_epochs=warmup_epochs,
        early_stopping_patience=early_stopping_patience,
        threshold_steps=threshold_steps,
        asym_gamma_neg=asym_gamma_neg,
        asym_gamma_pos=asym_gamma_pos,
        asym_clip=asym_clip,
        resume_from=resume_from,
    )

    stop_event = threading.Event()
    sync_thread: threading.Thread | None = None
    if sync_local:
        sync_thread = threading.Thread(
            target=poll_run_outputs,
            kwargs={
                "run_name": resolved_run_name,
                "destination": DEFAULT_OUTPUT_DIR,
                "interval_seconds": sync_interval_seconds,
                "stop_event": stop_event,
            },
            daemon=True,
        )
        sync_thread.start()

    try:
        result = train_modal.remote(config)
    finally:
        stop_event.set()
        if sync_thread is not None:
            sync_thread.join(timeout=max(sync_interval_seconds, 1.0) + 5.0)
        if sync_local:
            sync_run_outputs(run_name=resolved_run_name, destination=DEFAULT_OUTPUT_DIR)

    print(json.dumps(result, indent=2, sort_keys=True))
