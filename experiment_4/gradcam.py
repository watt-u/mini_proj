from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiment_4.config import CLASS_NAMES, DEFAULT_IMAGE_ROOT, DEFAULT_LABELS_CSV, DEFAULT_OUTPUT_DIR, DEFAULT_SHARD_MANIFEST
from experiment_4.dataset import create_datasets
from experiment_4.model import build_model
from experiment_4.shards import ShardArchiveCache
from experiment_4.transforms import build_eval_transform


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a Grad-CAM explanation for one sampled experiment_4 image.")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test", choices=("train", "val", "test"))
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--positive-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--label", type=str, default="")
    parser.add_argument("--label-index", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--shard-manifest", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    return parser


class GradCamRecorder:
    def __init__(self, target_layer: nn.Module) -> None:
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()
        output.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient: torch.Tensor) -> None:
        self.gradients = gradient.detach()

    def close(self) -> None:
        self._forward_handle.remove()


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def resolve_run_dir(output_dir: Path, run_name: str) -> Path:
    run_dir = output_dir / run_name
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    return run_dir


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _get_config_path(run_dir: Path) -> Path:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Run config not found: {config_path}")
    return config_path


def _resolve_data_paths(args: argparse.Namespace, run_config: dict[str, object]) -> tuple[Path | None, Path | None, Path | None]:
    labels_csv = args.labels_csv or _optional_path(run_config.get("labels_csv"))
    data_root = args.data_root or _optional_path(run_config.get("data_root"))
    shard_manifest = args.shard_manifest or _optional_path(run_config.get("shard_manifest"))
    return labels_csv, data_root, shard_manifest


def _path_exists(path: Path | None) -> bool:
    return path is not None and path.exists()


def _resolve_available_data_source(
    labels_csv: Path | None,
    data_root: Path | None,
    shard_manifest: Path | None,
) -> tuple[Path | None, Path | None, Path | None, str]:
    if _path_exists(shard_manifest):
        return None, None, shard_manifest, "configured_shard_manifest"

    if _path_exists(labels_csv) and _path_exists(data_root):
        return labels_csv, data_root, None, "configured_loose_dataset"

    if DEFAULT_SHARD_MANIFEST.exists():
        return None, None, DEFAULT_SHARD_MANIFEST, "default_shard_manifest"

    if DEFAULT_LABELS_CSV.exists() and DEFAULT_IMAGE_ROOT.exists():
        return DEFAULT_LABELS_CSV, DEFAULT_IMAGE_ROOT, None, "default_loose_dataset"

    missing_paths = {
        "labels_csv": None if labels_csv is None else str(labels_csv),
        "data_root": None if data_root is None else str(data_root),
        "shard_manifest": None if shard_manifest is None else str(shard_manifest),
        "default_labels_csv": str(DEFAULT_LABELS_CSV),
        "default_data_root": str(DEFAULT_IMAGE_ROOT),
        "default_shard_manifest": str(DEFAULT_SHARD_MANIFEST),
    }
    raise FileNotFoundError(
        "No local dataset source was available for Grad-CAM sampling. "
        "If the run was trained on Modal, pass a local `--shard-manifest` or ensure `dataset/images` and "
        "`dataset/Data_Entry_2017_v2020.csv` exist locally. "
        f"Checked paths: {json.dumps(missing_paths, sort_keys=True)}"
    )


def _optional_path(value: object) -> Path | None:
    if isinstance(value, str) and value:
        return Path(value)
    return None


def _get_split_frame(bundle, split_name: str) -> pd.DataFrame:
    if split_name == "train":
        return bundle.train_frame
    if split_name == "val":
        return bundle.val_frame
    return bundle.test_frame


def _select_sample(frame: pd.DataFrame, sample_index: int | None, sample_seed: int, positive_only: bool) -> tuple[pd.Series, int]:
    candidate_frame = frame
    if positive_only:
        mask = frame["labels"].map(lambda values: bool(np.asarray(values, dtype=np.float32).sum() > 0.0))
        candidate_frame = frame.loc[mask].reset_index(drop=True)
        if candidate_frame.empty:
            raise ValueError("No positive-label rows available in the requested split")

    if sample_index is not None:
        if sample_index < 0 or sample_index >= len(candidate_frame):
            raise IndexError(f"sample_index={sample_index} is outside available range 0..{len(candidate_frame) - 1}")
        return candidate_frame.iloc[sample_index], sample_index

    rng = np.random.default_rng(sample_seed)
    chosen_index = int(rng.integers(0, len(candidate_frame)))
    return candidate_frame.iloc[chosen_index], chosen_index


def _open_image(row: pd.Series, archive_cache: ShardArchiveCache | None = None) -> Image.Image:
    if "shard_path" in row and pd.notna(row["shard_path"]):
        if archive_cache is None:
            raise ValueError("archive_cache is required for shard-backed rows")
        return archive_cache.open_image(Path(str(row["shard_path"])), str(row["member_name"]))
    return Image.open(Path(str(row["image_path"])))


def _preprocess_for_display(image: Image.Image, image_size: int) -> Image.Image:
    resized = F.resize(image, int(image_size * 1.05), interpolation=InterpolationMode.BILINEAR)
    cropped = F.center_crop(resized, [image_size, image_size])
    return cropped


def _resolve_target_layer(model: nn.Module, backbone: str) -> nn.Module:
    normalized = backbone.lower()
    if normalized == "resnet18":
        return model.layer4[-1]
    if normalized == "densenet121":
        return model.features
    if normalized == "efficientnet_b0":
        return model.features[-1]
    if normalized == "convnext_base":
        return model.features[-1]
    raise ValueError(f"Unsupported backbone '{backbone}' for Grad-CAM")


def _resolve_target_label(probabilities: np.ndarray, label_name: str, label_index: int | None) -> int:
    if label_index is not None:
        if label_index < 0 or label_index >= len(CLASS_NAMES):
            raise IndexError(f"label_index={label_index} is outside valid range 0..{len(CLASS_NAMES) - 1}")
        return label_index
    if label_name:
        if label_name not in CLASS_NAMES:
            raise ValueError(f"Unknown label '{label_name}'. Expected one of: {', '.join(CLASS_NAMES)}")
        return CLASS_NAMES.index(label_name)
    return int(probabilities.argmax())


def _compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_index: int,
) -> np.ndarray:
    recorder = GradCamRecorder(target_layer)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        target_score = logits[0, target_index]
        target_score.backward()

        if recorder.activations is None or recorder.gradients is None:
            raise RuntimeError("Failed to capture Grad-CAM activations or gradients")

        gradients = recorder.gradients[0]
        activations = recorder.activations[0]
        weights = gradients.mean(dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * activations, dim=0)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        max_value = cam.max()
        if torch.isfinite(max_value) and float(max_value) > 0.0:
            cam = cam / max_value
        return cam.detach().cpu().numpy().astype(np.float32)
    finally:
        recorder.close()


def _heatmap_to_image(cam: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    cam_tensor = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
    resized = torch.nn.functional.interpolate(cam_tensor, size=output_size, mode="bilinear", align_corners=False)
    return resized.squeeze(0).squeeze(0).numpy()


def _overlay_heatmap(image_array: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    colored = plt.get_cmap("jet")(np.clip(heatmap, 0.0, 1.0))[..., :3]
    grayscale = np.repeat(image_array[..., None], 3, axis=2)
    overlay = (1.0 - alpha) * grayscale + alpha * colored
    return np.clip(overlay, 0.0, 1.0)


def _format_label_list(indices: list[int]) -> str:
    if not indices:
        return "none"
    return ", ".join(CLASS_NAMES[index] for index in indices)


def _top_predictions(probabilities: np.ndarray, top_k: int) -> list[dict[str, object]]:
    limit = max(1, min(top_k, len(CLASS_NAMES)))
    ranking = np.argsort(probabilities)[::-1][:limit]
    return [
        {
            "label": CLASS_NAMES[int(index)],
            "probability": float(probabilities[int(index)]),
        }
        for index in ranking
    ]


def _save_visualization(
    output_path: Path,
    display_image: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    target_label: str,
    target_probability: float,
    predicted_labels: str,
    true_labels: str,
    top_predictions: list[dict[str, object]],
    image_id: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.2]})
    axes[0].imshow(display_image, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("Processed X-ray")
    axes[0].axis("off")

    axes[1].imshow(display_image, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Grad-CAM: {target_label}")
    axes[1].axis("off")

    axes[2].imshow(overlay, vmin=0.0, vmax=1.0)
    axes[2].axis("off")
    top_lines = "\n".join(
        f"- {item['label']}: {float(item['probability']):.3f}"
        for item in top_predictions
    )
    axes[2].text(
        0.02,
        0.98,
        "\n".join(
            [
                f"Image: {image_id}",
                f"Target label: {target_label}",
                f"Target probability: {target_probability:.3f}",
                f"Predicted labels: {predicted_labels}",
                f"True labels: {true_labels}",
                "Top predictions:",
                top_lines,
            ]
        ),
        va="top",
        ha="left",
        transform=axes[2].transAxes,
        fontsize=10,
        family="monospace",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 8},
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_gradcam_summary(args: argparse.Namespace) -> dict[str, object]:
    run_dir = resolve_run_dir(args.output_dir.resolve(), args.run_name)
    config = load_json(_get_config_path(run_dir))

    labels_csv, data_root, shard_manifest = _resolve_data_paths(args, config)
    labels_csv, data_root, shard_manifest, data_source = _resolve_available_data_source(
        labels_csv=labels_csv,
        data_root=data_root,
        shard_manifest=shard_manifest,
    )

    image_size = int(config.get("image_size", 320))
    seed = int(config.get("seed", 42))
    backbone = str(config.get("backbone", "convnext_base"))
    checkpoint_path = (args.checkpoint or (run_dir / "best_model.pt")).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    bundle = create_datasets(
        labels_csv=labels_csv,
        image_root=data_root,
        shard_manifest=shard_manifest,
        image_size=image_size,
        train_fraction=0.8,
        val_fraction=0.1,
        seed=seed,
        max_train_samples=None,
        max_val_samples=None,
        max_test_samples=None,
        max_pos_weight=float(config.get("max_pos_weight", 20.0)),
        normalization_sample_size=int(config.get("normalization_sample_size", 1024)),
    )
    frame = _get_split_frame(bundle, args.split)
    row, sampled_index = _select_sample(
        frame=frame,
        sample_index=args.sample_index,
        sample_seed=args.sample_seed,
        positive_only=args.positive_only,
    )

    device = resolve_device(args.device)
    model = build_model(backbone=backbone, num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    eval_transform = build_eval_transform(
        image_size=image_size,
        mean=bundle.normalization_mean,
        std=bundle.normalization_std,
    )
    target_layer = _resolve_target_layer(model, backbone)

    archive_cache = ShardArchiveCache()
    try:
        with _open_image(row, archive_cache=archive_cache) as image:
            grayscale = image.convert("L")
            display_image = _preprocess_for_display(grayscale, image_size=image_size)
            input_tensor = eval_transform(grayscale).unsqueeze(0).to(device)
    finally:
        archive_cache.close()

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits)[0].detach().cpu().numpy().astype(np.float32)

    target_index = _resolve_target_label(probabilities, args.label, args.label_index)
    heatmap = _compute_gradcam(model, input_tensor, target_layer, target_index)

    display_array = np.asarray(display_image, dtype=np.float32) / 255.0
    resized_heatmap = _heatmap_to_image(heatmap, output_size=display_array.shape[:2])
    overlay = _overlay_heatmap(display_array, resized_heatmap)

    true_indices = [index for index, value in enumerate(np.asarray(row["labels"], dtype=np.float32)) if float(value) > 0.5]
    predicted_indices = [index for index, value in enumerate(probabilities) if float(value) >= 0.5]
    image_id = str(row.get("image_index", Path(str(row.get("image_path", "sample"))).name))
    target_label = CLASS_NAMES[target_index]
    output_path = run_dir / "gradcam" / f"{args.split}_sample_{sampled_index:04d}__{Path(image_id).stem}__{target_label}.png"
    summary_path = output_path.with_suffix(".json")
    top_predictions = _top_predictions(probabilities, args.top_k)

    _save_visualization(
        output_path=output_path,
        display_image=display_array,
        heatmap=resized_heatmap,
        overlay=overlay,
        target_label=target_label,
        target_probability=float(probabilities[target_index]),
        predicted_labels=_format_label_list(predicted_indices),
        true_labels=_format_label_list(true_indices),
        top_predictions=top_predictions,
        image_id=image_id,
    )

    summary = {
        "run_name": args.run_name,
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "data_source": data_source,
        "labels_csv": None if labels_csv is None else str(labels_csv),
        "data_root": None if data_root is None else str(data_root),
        "shard_manifest": None if shard_manifest is None else str(shard_manifest),
        "split": args.split,
        "sample_index": sampled_index,
        "sample_seed": args.sample_seed,
        "image_id": image_id,
        "predicted_labels": [CLASS_NAMES[index] for index in predicted_indices],
        "probabilities_by_class": {name: float(probabilities[index]) for index, name in enumerate(CLASS_NAMES)},
        "target_label": target_label,
        "target_probability": float(probabilities[target_index]),
        "true_labels": [CLASS_NAMES[index] for index in true_indices],
        "top_predictions": top_predictions,
        "visualization_path": str(output_path),
        "summary_path": str(summary_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = generate_gradcam_summary(args)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
