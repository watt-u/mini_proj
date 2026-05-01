from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from experiment_4.config import CLASS_NAMES, DEFAULT_IMAGE_ROOT, DEFAULT_LABELS_CSV, DEFAULT_OUTPUT_DIR
from experiment_4.dataset import create_datasets
from experiment_4.losses import AsymmetricLoss
from experiment_4.metrics import multilabel_f1, safe_macro_auprc_with_names, safe_macro_auroc_with_names, tune_thresholds
from experiment_4.model import build_model, split_backbone_and_head


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train experiment_4 NIH Chest X-ray models locally or on Modal.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument("--shard-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--backbone", type=str, default="convnext_base")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--backbone-learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--normalization-sample-size", type=int, default=1024)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--log-every-steps", type=int, default=100)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--threshold-steps", type=int, default=19)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--asym-gamma-neg", type=float, default=4.0)
    parser.add_argument("--asym-gamma-pos", type=float, default=1.0)
    parser.add_argument("--asym-clip", type=float, default=0.05)
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_arg_parser()
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_limit(value: int) -> int | None:
    return value if value > 0 else None


def resolve_run_name(run_name: str) -> str:
    if run_name:
        return run_name
    return f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def create_run_dir(output_dir: Path, run_name: str) -> Path:
    run_dir = output_dir / resolve_run_name(run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def resolve_resume_run_name(run_name: str, resume_from: Path | None) -> str:
    if run_name:
        return run_name
    if resume_from is not None:
        return resume_from.parent.parent.name
    return resolve_run_name(run_name)


def append_jsonl(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def log_metrics_to_tensorboard(writer: SummaryWriter, prefix: str, metrics: dict[str, object], step: int) -> None:
    for key in (
        "loss",
        "macro_auroc",
        "macro_auprc",
        "micro_f1",
        "macro_f1",
        "tuned_micro_f1",
        "tuned_macro_f1",
    ):
        value = metrics.get(key)
        if value is not None:
            writer.add_scalar(f"{prefix}/{key}", value, step)

    per_class_auroc = metrics.get("per_class_auroc")
    if isinstance(per_class_auroc, dict):
        for class_name, score in per_class_auroc.items():
            if score is not None:
                writer.add_scalar(f"{prefix}/per_class_auroc/{class_name}", score, step)

    per_class_ap = metrics.get("per_class_ap")
    if isinstance(per_class_ap, dict):
        for class_name, score in per_class_ap.items():
            if score is not None:
                writer.add_scalar(f"{prefix}/per_class_ap/{class_name}", score, step)

    per_class_thresholds = metrics.get("per_class_thresholds")
    if isinstance(per_class_thresholds, dict):
        for class_name, threshold in per_class_thresholds.items():
            writer.add_scalar(f"{prefix}/thresholds/{class_name}", threshold, step)


def make_serializable_args(args: argparse.Namespace) -> dict[str, object]:
    payload: dict[str, object] = {}
    for key, value in vars(args).items():
        payload[key] = str(value) if isinstance(value, Path) else value
    return payload


def create_dataloaders(args: argparse.Namespace):
    bundle = create_datasets(
        labels_csv=None if args.shard_manifest else args.labels_csv,
        image_root=None if args.shard_manifest else args.data_root,
        shard_manifest=args.shard_manifest,
        image_size=args.image_size,
        train_fraction=0.8,
        val_fraction=0.1,
        seed=args.seed,
        max_train_samples=maybe_limit(args.max_train_samples),
        max_val_samples=maybe_limit(args.max_val_samples),
        max_test_samples=maybe_limit(args.max_test_samples),
        max_pos_weight=args.max_pos_weight,
        normalization_sample_size=args.normalization_sample_size,
    )

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(bundle.train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(bundle.val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(bundle.test_dataset, shuffle=False, **loader_kwargs)
    return bundle, train_loader, val_loader, test_loader


def build_scheduler(optimizer: AdamW, epochs: int, warmup_epochs: int):
    normalized_warmup_epochs = max(0, warmup_epochs)
    if epochs <= 1:
        return None

    if normalized_warmup_epochs <= 0:
        return CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.2,
        end_factor=1.0,
        total_iters=min(normalized_warmup_epochs, epochs),
    )
    cosine_epochs = max(epochs - normalized_warmup_epochs, 1)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_epochs)
    if normalized_warmup_epochs >= epochs:
        return warmup_scheduler
    return SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[normalized_warmup_epochs])


def build_optimizer(model: nn.Module, args: argparse.Namespace) -> AdamW:
    backbone_parameters, head_parameters = split_backbone_and_head(model, args.backbone)
    return AdamW(
        [
            {
                "params": backbone_parameters,
                "lr": args.backbone_learning_rate,
                "weight_decay": args.weight_decay,
            },
            {
                "params": head_parameters,
                "lr": args.learning_rate,
                "weight_decay": args.weight_decay,
            },
        ]
    )


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: AdamW | None = None,
    scaler: GradScaler | None = None,
    amp_enabled: bool = False,
    epoch: int = 0,
    split_name: str = "train",
    log_every_steps: int = 100,
) -> tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for step, (inputs, targets) in enumerate(dataloader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if device.type == "cuda":
                inputs = inputs.contiguous(memory_format=torch.channels_last)

            with autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(inputs)
                loss = criterion(logits, targets)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            probabilities = torch.sigmoid(logits)
            total_loss += loss.item() * inputs.size(0)
            all_targets.append(targets.detach().cpu().numpy())
            all_probabilities.append(probabilities.detach().cpu().numpy())

            if log_every_steps > 0 and (step == 1 or step % log_every_steps == 0 or step == len(dataloader)):
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "split": split_name,
                            "step": step,
                            "total_steps": len(dataloader),
                            "loss": float(loss.item()),
                            "device": str(device),
                        },
                        sort_keys=True,
                    )
                )

    mean_loss = total_loss / max(len(dataloader.dataset), 1)
    return mean_loss, np.concatenate(all_targets), np.concatenate(all_probabilities)


def evaluate_split(
    loss: float,
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold_steps: int,
    tuned_thresholds: list[float] | None = None,
) -> dict[str, object]:
    macro_auroc, per_class_auroc = safe_macro_auroc_with_names(targets, probabilities, CLASS_NAMES)
    macro_auprc, per_class_ap = safe_macro_auprc_with_names(targets, probabilities, CLASS_NAMES)
    fixed_f1 = multilabel_f1(targets, probabilities, thresholds=0.5)
    metrics: dict[str, object] = {
        "loss": loss,
        "macro_auroc": macro_auroc,
        "per_class_auroc": per_class_auroc,
        "macro_auprc": macro_auprc,
        "per_class_ap": per_class_ap,
        **fixed_f1,
    }

    if tuned_thresholds is None:
        threshold_summary = tune_thresholds(targets, probabilities, CLASS_NAMES, threshold_steps=threshold_steps)
    else:
        threshold_summary = {
            "thresholds": tuned_thresholds,
            "per_class_thresholds": dict(zip(CLASS_NAMES, tuned_thresholds, strict=False)),
            "per_class_f1": {},
            **multilabel_f1(targets, probabilities, thresholds=tuned_thresholds),
        }

    metrics["tuned_micro_f1"] = threshold_summary["micro_f1"]
    metrics["tuned_macro_f1"] = threshold_summary["macro_f1"]
    metrics["thresholds"] = threshold_summary["thresholds"]
    metrics["per_class_thresholds"] = threshold_summary["per_class_thresholds"]
    per_class_f1 = threshold_summary.get("per_class_f1")
    if isinstance(per_class_f1, dict) and per_class_f1:
        metrics["per_class_f1"] = per_class_f1
    return metrics


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def write_jsonl(path: Path, payloads: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for payload in payloads:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []

    payloads: list[dict[str, object]] = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


def _epoch_number(payload: dict[str, object]) -> int | None:
    epoch = payload.get("epoch")
    return epoch if isinstance(epoch, int) else None


def trim_epoch_history(epoch_payloads: list[dict[str, object]], start_epoch: int) -> list[dict[str, object]]:
    return [payload for payload in epoch_payloads if (_epoch_number(payload) or 0) < start_epoch]


def rebuild_tensorboard_history(writer: SummaryWriter, epoch_payloads: list[dict[str, object]]) -> None:
    for epoch_summary in epoch_payloads:
        epoch = _epoch_number(epoch_summary)
        if epoch is None:
            continue

        train_metrics = epoch_summary.get("train")
        if isinstance(train_metrics, dict):
            log_metrics_to_tensorboard(writer, "train", train_metrics, epoch)

        val_metrics = epoch_summary.get("val")
        if isinstance(val_metrics, dict):
            log_metrics_to_tensorboard(writer, "val", val_metrics, epoch)

        duration_seconds = epoch_summary.get("duration_seconds")
        if isinstance(duration_seconds, int | float):
            writer.add_scalar("runtime/epoch_duration_seconds", duration_seconds, epoch)

        learning_rate = epoch_summary.get("learning_rate")
        if isinstance(learning_rate, int | float):
            writer.add_scalar("optimizer/head_learning_rate", learning_rate, epoch)

        backbone_learning_rate = epoch_summary.get("backbone_learning_rate")
        if isinstance(backbone_learning_rate, int | float):
            writer.add_scalar("optimizer/backbone_learning_rate", backbone_learning_rate, epoch)


def _load_model_state(path: Path, model: nn.Module, device: torch.device) -> dict[str, object]:
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint
    model.load_state_dict(checkpoint)
    return {"model_state_dict": checkpoint}


def load_resume_state(
    resume_from: Path,
    model: nn.Module,
    optimizer: AdamW,
    scaler: GradScaler,
    scheduler,
    device: torch.device,
) -> tuple[int, float, list[float] | None, Path | None]:
    checkpoint = torch.load(resume_from, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError(
                f"Resume checkpoint {resume_from} is missing optimizer state. Resume from checkpoints/epoch_XXX.pt, not best_model.pt."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        scaler_state = checkpoint.get("scaler_state_dict")
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if scheduler is not None and scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_macro_auroc = float(checkpoint.get("best_macro_auroc", float("-inf")))
        best_thresholds = checkpoint.get("best_thresholds")
        best_model_path_value = checkpoint.get("best_model_path")
        best_model_path = Path(best_model_path_value) if isinstance(best_model_path_value, str) and best_model_path_value else None
        return start_epoch, best_macro_auroc, best_thresholds, best_model_path

    raise ValueError(f"Resume checkpoint {resume_from} is not a full training checkpoint. Resume from checkpoints/epoch_XXX.pt.")


def run_training(
    args: argparse.Namespace,
    after_epoch: Callable[[int, Path, dict[str, object]], None] | None = None,
) -> dict[str, object]:
    set_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    resolved_run_name = resolve_resume_run_name(args.run_name, args.resume_from)
    run_dir = create_run_dir(args.output_dir, resolved_run_name)
    checkpoints_dir = run_dir / "checkpoints"
    tensorboard_dir = run_dir / "tensorboard"
    metrics_jsonl_path = run_dir / "metrics.jsonl"
    config_path = run_dir / "config.json"
    metrics_json_path = run_dir / "metrics.json"
    thresholds_json_path = run_dir / "best_thresholds.json"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    bundle, train_loader, val_loader, test_loader = create_dataloaders(args)
    model = build_model(backbone=args.backbone, num_classes=len(CLASS_NAMES), pretrained=args.pretrained).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    criterion = AsymmetricLoss(
        gamma_neg=args.asym_gamma_neg,
        gamma_pos=args.asym_gamma_pos,
        clip=args.asym_clip,
    )
    optimizer = build_optimizer(model=model, args=args)
    scheduler = build_scheduler(optimizer=optimizer, epochs=args.epochs, warmup_epochs=args.warmup_epochs)
    amp_enabled = args.amp and device.type == "cuda"
    scaler = GradScaler(device="cuda", enabled=amp_enabled)

    save_json(config_path, make_serializable_args(args))

    best_model_path = run_dir / "best_model.pt"
    best_thresholds: list[float] | None = None
    start_epoch = 1
    best_macro_auroc = float("-inf")
    if args.resume_from is not None:
        start_epoch, best_macro_auroc, resumed_best_thresholds, resumed_best_model_path = load_resume_state(
            resume_from=args.resume_from,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            device=device,
        )
        if resumed_best_thresholds is not None:
            best_thresholds = [float(value) for value in resumed_best_thresholds]
        if resumed_best_model_path is not None:
            best_model_path = resumed_best_model_path
        print(
            json.dumps(
                {
                    "event": "resume_loaded",
                    "resume_from": str(args.resume_from),
                    "start_epoch": start_epoch,
                    "best_macro_auroc": None if best_macro_auroc == float("-inf") else best_macro_auroc,
                    "run_dir": str(run_dir),
                },
                sort_keys=True,
            )
        )

    if start_epoch > args.epochs:
        raise ValueError(f"Resume checkpoint is already at epoch {start_epoch - 1}, which exceeds requested epochs={args.epochs}")

    run_summary: dict[str, object]
    existing_epoch_summaries: list[dict[str, object]] = []
    if args.resume_from is not None and metrics_json_path.exists():
        run_summary = load_json(metrics_json_path)
    else:
        run_summary = {"epochs": []}

    existing_epochs = run_summary.get("epochs")
    if isinstance(existing_epochs, list):
        existing_epoch_summaries = [payload for payload in existing_epochs if isinstance(payload, dict)]
    elif args.resume_from is not None:
        existing_epoch_summaries = load_jsonl(metrics_jsonl_path)

    if args.resume_from is not None:
        existing_epoch_summaries = trim_epoch_history(existing_epoch_summaries, start_epoch)
        run_summary["epochs"] = existing_epoch_summaries
        write_jsonl(metrics_jsonl_path, existing_epoch_summaries)
        if tensorboard_dir.exists():
            shutil.rmtree(tensorboard_dir)
    else:
        run_summary["epochs"] = existing_epoch_summaries

    run_summary.update(
        {
            "device": str(device),
            "class_names": CLASS_NAMES,
            "run_dir": str(run_dir),
            "data_mode": bundle.data_mode,
            "train_size": len(bundle.train_dataset),
            "val_size": len(bundle.val_dataset),
            "test_size": len(bundle.test_dataset),
            "backbone": args.backbone,
            "normalization_mean": bundle.normalization_mean,
            "normalization_std": bundle.normalization_std,
            "loss_name": "asymmetric_loss",
            "backbone_learning_rate": args.backbone_learning_rate,
            "head_learning_rate": args.learning_rate,
        }
    )
    save_json(metrics_json_path, run_summary)

    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    rebuild_tensorboard_history(writer, existing_epoch_summaries)

    epochs_without_improvement = 0

    for epoch in range(start_epoch, args.epochs + 1):
        started_at = time.time()
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "event": "epoch_start",
                    "train_steps": len(train_loader),
                    "val_steps": len(val_loader),
                    "learning_rate": optimizer.param_groups[1]["lr"],
                    "backbone_learning_rate": optimizer.param_groups[0]["lr"],
                },
                sort_keys=True,
            )
        )

        train_loss, train_targets, train_probabilities = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            amp_enabled=amp_enabled,
            epoch=epoch,
            split_name="train",
            log_every_steps=args.log_every_steps,
        )
        val_loss, val_targets, val_probabilities = run_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            scaler=None,
            amp_enabled=amp_enabled,
            epoch=epoch,
            split_name="val",
            log_every_steps=args.log_every_steps,
        )

        train_metrics = evaluate_split(train_loss, train_targets, train_probabilities, threshold_steps=args.threshold_steps)
        val_metrics = evaluate_split(val_loss, val_targets, val_probabilities, threshold_steps=args.threshold_steps)
        epoch_summary = {
            "epoch": epoch,
            "duration_seconds": time.time() - started_at,
            "learning_rate": optimizer.param_groups[1]["lr"],
            "backbone_learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
        }
        run_summary["epochs"].append(epoch_summary)
        append_jsonl(metrics_jsonl_path, epoch_summary)
        log_metrics_to_tensorboard(writer, "train", train_metrics, epoch)
        log_metrics_to_tensorboard(writer, "val", val_metrics, epoch)
        writer.add_scalar("runtime/epoch_duration_seconds", epoch_summary["duration_seconds"], epoch)
        writer.add_scalar("optimizer/head_learning_rate", optimizer.param_groups[1]["lr"], epoch)
        writer.add_scalar("optimizer/backbone_learning_rate", optimizer.param_groups[0]["lr"], epoch)

        current_macro_auroc = val_metrics["macro_auroc"]
        if current_macro_auroc is not None and current_macro_auroc > best_macro_auroc:
            best_macro_auroc = current_macro_auroc
            best_thresholds = [float(value) for value in val_metrics["thresholds"]]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_macro_auroc": best_macro_auroc,
                    "best_thresholds": best_thresholds,
                    "epoch": epoch,
                },
                best_model_path,
            )
            save_json(
                thresholds_json_path,
                {
                    "best_epoch": epoch,
                    "best_macro_auroc": best_macro_auroc,
                    "thresholds": dict(zip(CLASS_NAMES, best_thresholds, strict=False)),
                },
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if args.checkpoint_every > 0 and epoch % args.checkpoint_every == 0:
            checkpoint_path = checkpoints_dir / f"epoch_{epoch:03d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state_dict": scaler.state_dict() if amp_enabled else None,
                    "best_macro_auroc": best_macro_auroc,
                    "best_thresholds": best_thresholds,
                    "best_model_path": str(best_model_path) if best_model_path.exists() else None,
                },
                checkpoint_path,
            )

        if after_epoch is not None:
            after_epoch(epoch, run_dir, epoch_summary)

        if scheduler is not None:
            scheduler.step()

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            print(
                json.dumps(
                    {
                        "event": "early_stopping",
                        "epoch": epoch,
                        "best_macro_auroc": None if best_macro_auroc == float("-inf") else best_macro_auroc,
                        "epochs_without_improvement": epochs_without_improvement,
                    },
                    sort_keys=True,
                )
            )
            break

    if best_model_path.exists():
        best_model_checkpoint = _load_model_state(best_model_path, model=model, device=device)
        if best_thresholds is None:
            restored_thresholds = best_model_checkpoint.get("best_thresholds")
            if isinstance(restored_thresholds, list):
                best_thresholds = [float(value) for value in restored_thresholds]

    test_loss, test_targets, test_probabilities = run_epoch(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        scaler=None,
        amp_enabled=amp_enabled,
        epoch=args.epochs,
        split_name="test",
        log_every_steps=args.log_every_steps,
    )
    run_summary["test"] = evaluate_split(
        test_loss,
        test_targets,
        test_probabilities,
        threshold_steps=args.threshold_steps,
        tuned_thresholds=best_thresholds,
    )
    run_summary["best_model_path"] = str(best_model_path) if best_model_path.exists() else None
    run_summary["best_macro_auroc"] = None if best_macro_auroc == float("-inf") else best_macro_auroc
    run_summary["best_thresholds"] = dict(zip(CLASS_NAMES, best_thresholds, strict=False)) if best_thresholds is not None else None
    run_summary["pos_weight"] = bundle.pos_weight.tolist()
    save_json(metrics_json_path, run_summary)
    log_metrics_to_tensorboard(writer, "test", run_summary["test"], args.epochs)
    writer.flush()
    writer.close()

    print(json.dumps(run_summary, indent=2, sort_keys=True))
    return run_summary


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
