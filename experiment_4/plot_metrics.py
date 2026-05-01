from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot Experiment 4 metrics from a metrics.json file.")
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=Path("experiment_4/outputs/exp4_convnext_base/metrics.json"),
        help="Path to an experiment_4 metrics.json file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output plots. Defaults to <metrics parent>/plots.",
    )
    return parser


def load_metrics(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_split_metric(epochs: list[dict[str, object]], metric_name: str, output_dir: Path) -> None:
    epoch_numbers = [int(epoch_summary["epoch"]) for epoch_summary in epochs]
    train_values = [float(epoch_summary["train"][metric_name]) for epoch_summary in epochs]
    val_values = [float(epoch_summary["val"][metric_name]) for epoch_summary in epochs]

    fig, axis = plt.subplots(figsize=(9, 5))
    axis.plot(epoch_numbers, train_values, marker="o", linewidth=2, label="train")
    axis.plot(epoch_numbers, val_values, marker="o", linewidth=2, label="val")
    axis.set_title(metric_name.replace("_", " ").title())
    axis.set_xlabel("Epoch")
    axis.set_ylabel(metric_name)
    axis.set_xticks(epoch_numbers)
    axis.grid(True, alpha=0.3)
    axis.legend()
    save_figure(output_dir / f"{metric_name}.png")


def plot_per_class_bars(values: dict[str, float], title: str, ylabel: str, output_path: Path) -> None:
    filtered_items = [(label, float(value)) for label, value in values.items() if value is not None]
    if not filtered_items:
        raise ValueError(f"No plottable values were available for {title}")

    labels = [label for label, _ in filtered_items]
    metric_values = [value for _, value in filtered_items]

    fig, axis = plt.subplots(figsize=(12, 6))
    axis.bar(labels, metric_values, color="#355C7D")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.tick_params(axis="x", rotation=45)
    axis.grid(True, axis="y", alpha=0.3)
    save_figure(output_path)


def main() -> None:
    args = build_arg_parser().parse_args()
    metrics_path = args.metrics_path.resolve()
    run_metrics = load_metrics(metrics_path)

    output_dir = args.output_dir.resolve() if args.output_dir is not None else metrics_path.parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = run_metrics.get("epochs")
    if not isinstance(epochs, list) or not epochs:
        raise ValueError(f"No epoch history found in {metrics_path}")

    for metric_name in ("loss", "macro_auroc", "macro_auprc", "macro_f1", "micro_f1"):
        plot_split_metric(epochs, metric_name, output_dir)

    test_metrics = run_metrics.get("test")
    if not isinstance(test_metrics, dict):
        raise ValueError(f"No test metrics found in {metrics_path}")

    per_class_auroc = test_metrics.get("per_class_auroc")
    if not isinstance(per_class_auroc, dict):
        raise ValueError(f"No test per_class_auroc found in {metrics_path}")
    plot_per_class_bars(
        per_class_auroc,
        title="Test Per-Class AUROC",
        ylabel="AUROC",
        output_path=output_dir / "test_per_class_auroc.png",
    )

    per_class_ap = test_metrics.get("per_class_ap")
    if not isinstance(per_class_ap, dict):
        raise ValueError(f"No test per_class_ap found in {metrics_path}")
    plot_per_class_bars(
        per_class_ap,
        title="Test Per-Class AP",
        ylabel="Average Precision",
        output_path=output_dir / "test_per_class_ap.png",
    )

    per_class_thresholds = test_metrics.get("per_class_thresholds")
    if not isinstance(per_class_thresholds, dict):
        raise ValueError(f"No test per_class_thresholds found in {metrics_path}")
    plot_per_class_bars(
        per_class_thresholds,
        title="Test Per-Class Thresholds",
        ylabel="Threshold",
        output_path=output_dir / "test_per_class_thresholds.png",
    )

    print(f"Wrote plots to {output_dir}")


if __name__ == "__main__":
    main()
