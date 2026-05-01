from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_exploration.common import DEFAULT_LABELS_CSV, DEFAULT_OUTPUT_ROOT, CLASS_NAMES, ensure_output_dirs, explode_labels, load_metadata, write_json


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile NIH metadata for presentation-ready summaries.")
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser


def build_label_cooccurrence(frame: pd.DataFrame) -> pd.DataFrame:
    cooccurrence = pd.DataFrame(0, index=CLASS_NAMES, columns=CLASS_NAMES, dtype=int)
    for labels in frame["label_list"]:
        for left in labels:
            for right in labels:
                cooccurrence.loc[left, right] += 1
    return cooccurrence


def run_profile(labels_csv: Path, output_dir: Path) -> dict[str, object]:
    summaries_dir, _ = ensure_output_dirs(output_dir)
    frame = load_metadata(labels_csv)
    exploded = explode_labels(frame)

    patient_counts = frame.groupby("patient_id", dropna=True).size().rename("image_count").sort_values(ascending=False)
    label_counts = (
        exploded.groupby("label").size().reindex(CLASS_NAMES, fill_value=0).rename("image_count").reset_index().rename(columns={"index": "label"})
    )
    label_counts["image_pct"] = label_counts["image_count"] / len(frame)

    labels_per_image = frame.groupby("label_count").size().rename("image_count").reset_index()
    labels_per_image["image_pct"] = labels_per_image["image_count"] / len(frame)

    age_distribution = (
        frame.dropna(subset=["patient_age_years"])
        .groupby("patient_age_years")
        .size()
        .rename("image_count")
        .reset_index()
        .sort_values("patient_age_years")
    )

    sex_distribution = frame.groupby("patient_sex").size().rename("image_count").reset_index()
    sex_distribution["image_pct"] = sex_distribution["image_count"] / len(frame)

    view_distribution = frame.groupby("view_position").size().rename("image_count").reset_index()
    view_distribution["image_pct"] = view_distribution["image_count"] / len(frame)

    patient_summary = (
        frame.groupby("patient_id", dropna=True)
        .agg(
            image_count=("image_index", "size"),
            first_age_years=("patient_age_years", "min"),
            last_age_years=("patient_age_years", "max"),
            primary_sex=("patient_sex", lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown"),
        )
        .reset_index()
        .sort_values("image_count", ascending=False)
    )

    top_label_pairs = []
    for _, row in frame.iterrows():
        labels = sorted(row["label_list"])
        if len(labels) < 2:
            continue
        for index, left in enumerate(labels):
            for right in labels[index + 1 :]:
                top_label_pairs.append((left, right))

    pair_counts = (
        pd.Series(top_label_pairs).value_counts().rename_axis("pair").reset_index(name="image_count") if top_label_pairs else pd.DataFrame(columns=["pair", "image_count"])
    )
    if not pair_counts.empty:
        pair_counts[["label_a", "label_b"]] = pd.DataFrame(pair_counts["pair"].tolist(), index=pair_counts.index)
        pair_counts = pair_counts[["label_a", "label_b", "image_count"]]

    cooccurrence = build_label_cooccurrence(frame)

    overview = {
        "labels_csv": str(labels_csv),
        "total_images": int(len(frame)),
        "unique_patients": int(frame["patient_id"].nunique(dropna=True)),
        "average_images_per_patient": round(float(patient_counts.mean()), 2),
        "median_images_per_patient": round(float(patient_counts.median()), 2),
        "num_classes": len(CLASS_NAMES),
        "single_label_images": int((frame["label_count"] == 1).sum()),
        "multi_label_images": int((frame["label_count"] > 1).sum()),
        "no_finding_images": int(frame["No Finding"].sum()),
        "top_label": str(label_counts.sort_values("image_count", ascending=False).iloc[0]["label"]),
    }

    write_json(summaries_dir / "dataset_overview.json", overview)
    label_counts.to_csv(summaries_dir / "label_counts.csv", index=False)
    labels_per_image.to_csv(summaries_dir / "labels_per_image.csv", index=False)
    age_distribution.to_csv(summaries_dir / "age_distribution.csv", index=False)
    sex_distribution.to_csv(summaries_dir / "sex_distribution.csv", index=False)
    view_distribution.to_csv(summaries_dir / "view_distribution.csv", index=False)
    patient_summary.to_csv(summaries_dir / "patient_summary.csv", index=False)
    pair_counts.to_csv(summaries_dir / "top_label_pairs.csv", index=False)
    cooccurrence.to_csv(summaries_dir / "label_cooccurrence.csv")

    return overview


def main() -> None:
    args = build_arg_parser().parse_args()
    overview = run_profile(labels_csv=args.labels_csv, output_dir=args.output_dir)
    print(f"Wrote metadata summaries to {args.output_dir / 'summaries'}")
    print(overview)


if __name__ == "__main__":
    main()
