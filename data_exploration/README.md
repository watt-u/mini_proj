# Data Exploration

Script-first exploration for understanding the NIH Chest X-ray dataset before turning findings into presentation slides.

## Outputs

- local summary tables: `data_exploration/outputs/summaries/`
- local charts: `data_exploration/outputs/charts/`
- Modal image-profile outputs: output volume `nih-data-exploration-outputs` under `/mnt/out/data_exploration/`

## Install dependencies

```bash
uv sync
```

## 1. Build metadata summaries locally

This only reads `dataset/Data_Entry_2017_v2020.csv`.

```bash
uv run python -m data_exploration.profile_metadata
```

## 2. Render presentation charts locally

This reads the summary files written by the metadata profiling step.

```bash
uv run python -m data_exploration.plot_charts
```

## 3. Profile extracted images on Modal

This samples a fixed number of images from the Modal volume, validates metadata/image coverage, and writes image-derived summaries.

```bash
uv run modal run data_exploration/profile_modal_images.py --sample-size 1024 --seed 42 --output-subdir sample_1024
```

## Summary files

The local metadata script writes:

- `dataset_overview.json`
- `label_counts.csv`
- `labels_per_image.csv`
- `age_distribution.csv`
- `sex_distribution.csv`
- `view_distribution.csv`
- `patient_summary.csv`
- `top_label_pairs.csv`
- `label_cooccurrence.csv`

The Modal image script writes:

- `image_inventory.json`
- `pixel_summary.json`
- `image_shape_summary.csv`
- `sample_images.csv`
- `sampled_image_metrics.csv`

## Charts

The chart script produces:

- `01_dataset_headlines.png`
- `02_label_prevalence.png`
- `03_labels_per_image.png`
- `04_age_distribution.png`
- `05_sex_distribution.png`
- `06_view_position.png`
- `07_images_per_patient.png`
- `08_label_cooccurrence.png`

## Notes

- `profile_modal_images.py` uses a fixed random sample for speed.
- The plotting step is local-only and does not require Modal access.
- Re-run `plot_charts.py` after refreshing summaries if you want updated slide assets.
