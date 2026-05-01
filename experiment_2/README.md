# Experiment 2

This folder contains a shard-first NIH ChestX-ray baseline intended for Modal training directly from plain `.tar` shards.

## Data assumptions

Local loose-file defaults remain available:

- images: `dataset/images/`
- labels: `dataset/Data_Entry_2017_v2020.csv`

Shard-first Modal paths:

- shard manifest: `/mnt/nih/metadata/shard_manifest.csv`
- shard files: `/mnt/nih/shards/images-*.tar`

The shard manifest is the source of truth for sample discovery and patient-group splitting.

## Smoke test

```bash
uv run python -m experiment_2.smoke_test
```

## Local loose-file training

```bash
uv run python -m experiment_2.train --epochs 1 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

## Local shard-manifest training

```bash
uv run python -m experiment_2.train --shard-manifest dataset/shard_manifest.csv --epochs 1 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

## Modal training

```bash
uv run modal run experiment_2/modal_train.py
```

Modal outputs are written under `/mnt/out/experiment_2/` inside the training container and persisted to the configured output volume.
