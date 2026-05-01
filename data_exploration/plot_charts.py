from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_exploration.common import DEFAULT_OUTPUT_ROOT, ensure_output_dirs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render charts from exploration summary files.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def render_headline_card(overview: dict[str, object], charts_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.axis("off")
    lines = [
        "NIH Chest X-ray Dataset Overview",
        f"Total images: {overview['total_images']:,}",
        f"Unique patients: {overview['unique_patients']:,}",
        f"Average images per patient: {overview['average_images_per_patient']}",
        f"Median images per patient: {overview['median_images_per_patient']}",
        f"Classes: {overview['num_classes']}",
        f"Single-label images: {overview['single_label_images']:,}",
        f"Multi-label images: {overview['multi_label_images']:,}",
        f"Top label: {overview['top_label']}",
    ]
    for index, line in enumerate(lines):
        fontsize = 24 if index == 0 else 18
        axis.text(0.05, 0.92 - index * 0.1, line, fontsize=fontsize, ha="left", va="top")
    save_figure(charts_dir / "01_dataset_headlines.png")


def render_label_prevalence(label_counts: pd.DataFrame, charts_dir: Path) -> None:
    plot_frame = label_counts.sort_values("image_count", ascending=True)
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(plot_frame["label"], plot_frame["image_count"], color="#355C7D")
    axis.set_title("Label prevalence")
    axis.set_xlabel("Image count")
    save_figure(charts_dir / "02_label_prevalence.png")


def render_labels_per_image(labels_per_image: pd.DataFrame, charts_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.bar(labels_per_image["label_count"].astype(str), labels_per_image["image_count"], color="#6C5B7B")
    axis.set_title("Labels per image")
    axis.set_xlabel("Number of labels")
    axis.set_ylabel("Image count")
    save_figure(charts_dir / "03_labels_per_image.png")


def render_age_distribution(age_distribution: pd.DataFrame, charts_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.plot(age_distribution["patient_age_years"], age_distribution["image_count"], color="#C06C84", linewidth=2)
    axis.set_title("Patient age distribution")
    axis.set_xlabel("Age")
    axis.set_ylabel("Image count")
    save_figure(charts_dir / "04_age_distribution.png")


def render_sex_distribution(sex_distribution: pd.DataFrame, charts_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.bar(sex_distribution["patient_sex"], sex_distribution["image_count"], color="#F67280")
    axis.set_title("Sex distribution")
    axis.set_ylabel("Image count")
    save_figure(charts_dir / "05_sex_distribution.png")


def render_view_distribution(view_distribution: pd.DataFrame, charts_dir: Path) -> None:
    plot_frame = view_distribution.sort_values("image_count", ascending=False)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.bar(plot_frame["view_position"], plot_frame["image_count"], color="#99B898")
    axis.set_title("View position distribution")
    axis.set_ylabel("Image count")
    save_figure(charts_dir / "06_view_position.png")


def render_images_per_patient(patient_summary: pd.DataFrame, charts_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    bins = np.arange(1, min(int(patient_summary["image_count"].max()), 30) + 2)
    axis.hist(patient_summary["image_count"], bins=bins, color="#2A363B", edgecolor="white")
    axis.set_title("Images per patient")
    axis.set_xlabel("Images per patient")
    axis.set_ylabel("Patient count")
    save_figure(charts_dir / "07_images_per_patient.png")


def render_label_cooccurrence(cooccurrence: pd.DataFrame, charts_dir: Path) -> None:
    plot_frame = cooccurrence.drop(index="No Finding", columns="No Finding", errors="ignore").copy()
    raw_matrix = plot_frame.to_numpy(copy=True)
    np.fill_diagonal(raw_matrix, 0)

    matrix = np.log1p(raw_matrix)
    fig, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(matrix, cmap="magma")
    axis.set_title("Label co-occurrence (off-diagonal, log scale)")
    axis.set_xticks(range(len(plot_frame.columns)))
    axis.set_xticklabels(plot_frame.columns, rotation=60, ha="right")
    axis.set_yticks(range(len(plot_frame.index)))
    axis.set_yticklabels(plot_frame.index)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    threshold = np.quantile(raw_matrix[raw_matrix > 0], 0.88) if np.any(raw_matrix > 0) else 0
    for row_index in range(raw_matrix.shape[0]):
        for column_index in range(raw_matrix.shape[1]):
            value = raw_matrix[row_index, column_index]
            if value < threshold:
                continue
            text_color = "white" if matrix[row_index, column_index] > matrix.max() * 0.45 else "black"
            axis.text(column_index, row_index, f"{int(value)}", ha="center", va="center", fontsize=8, color=text_color)

    save_figure(charts_dir / "08_label_cooccurrence.png")


def render_top_label_pairs(top_label_pairs: pd.DataFrame, charts_dir: Path) -> None:
    plot_frame = top_label_pairs.head(12).copy()
    plot_frame["pair_label"] = plot_frame["label_a"] + " + " + plot_frame["label_b"]

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(plot_frame["pair_label"][::-1], plot_frame["image_count"][::-1], color="#4E79A7")
    axis.set_title("Top co-occurring label pairs")
    axis.set_xlabel("Image count")
    save_figure(charts_dir / "09_top_label_pairs.png")


def main() -> None:
    args = build_arg_parser().parse_args()
    summaries_dir, charts_dir = ensure_output_dirs(args.output_dir)

    overview = json.loads((summaries_dir / "dataset_overview.json").read_text())
    label_counts = pd.read_csv(summaries_dir / "label_counts.csv")
    labels_per_image = pd.read_csv(summaries_dir / "labels_per_image.csv")
    age_distribution = pd.read_csv(summaries_dir / "age_distribution.csv")
    sex_distribution = pd.read_csv(summaries_dir / "sex_distribution.csv")
    view_distribution = pd.read_csv(summaries_dir / "view_distribution.csv")
    patient_summary = pd.read_csv(summaries_dir / "patient_summary.csv")
    cooccurrence = pd.read_csv(summaries_dir / "label_cooccurrence.csv", index_col=0)
    top_label_pairs = pd.read_csv(summaries_dir / "top_label_pairs.csv")

    render_headline_card(overview, charts_dir)
    render_label_prevalence(label_counts, charts_dir)
    render_labels_per_image(labels_per_image, charts_dir)
    render_age_distribution(age_distribution, charts_dir)
    render_sex_distribution(sex_distribution, charts_dir)
    render_view_distribution(view_distribution, charts_dir)
    render_images_per_patient(patient_summary, charts_dir)
    render_label_cooccurrence(cooccurrence, charts_dir)
    render_top_label_pairs(top_label_pairs, charts_dir)

    print(f"Wrote charts to {charts_dir}")


if __name__ == "__main__":
    main()
