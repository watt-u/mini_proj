# Experiment 2

This folder contains a shard-first NIH ChestX-ray baseline intended for Modal training directly from plain `.tar` shards.

Compared with `experiment_1`, this experiment avoids the expensive container-start copy of loose PNGs into `/tmp` and reads samples directly from shard files on the mounted Modal volume.

## Data assumptions

Local loose-file defaults remain available:

- images: `dataset/images/`
- labels: `dataset/Data_Entry_2017_v2020.csv`

Shard-first Modal paths:

- shard manifest: `/mnt/nih/metadata/shard_manifest.csv`
- shard files: `/mnt/nih/shards/images-*.tar`

The shard manifest is the source of truth for sample discovery and patient-group splitting.

## Initial data ingestion (shards)

Before Modal training, populate the `nih-chestxray` volume with shard files and metadata using the ingestion entrypoint in `ingestion/modal_ingest_nih.py`.

Small validation run:

```bash
uv run modal run ingestion/modal_ingest_nih.py
```

Example larger run with explicit shard sizing:

```bash
uv run modal run ingestion/modal_ingest_nih.py --max-archives 12 --max-images 0 --images-per-shard 1024
```

This creates or updates:

- `/mnt/nih/metadata/Data_Entry_2017_v2020.csv`
- `/mnt/nih/metadata/shard_manifest.csv`
- `/mnt/nih/metadata/subset_manifest.csv`
- `/mnt/nih/shards/images-*.tar`

Reruns are incremental at the image level: already ingested image names are skipped and new images are appended into the next shard files.

## Modal defaults

- GPU: `L4`
- CPU: `16`
- memory: `16384` MB
- image size: `224`
- batch size: `32`
- epochs: `3`
- workers: `8`
- pretrained: enabled
- AMP: enabled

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

Recommended higher-throughput run:

```bash
uv run modal run experiment_2/modal_train.py --run-name exp2_bs256_cpu16 --batch-size 256 --num-workers 16 --epochs 3 --pretrained --amp
```

When you launch the Modal training entrypoint, it also starts a local poller that syncs the run directory from `nih-training-outputs` into `experiment_2/outputs/<run_name>` while the command is running.

To tune or disable local syncing:

```bash
uv run modal run experiment_2/modal_train.py --run-name exp2_sync --sync-interval-seconds 15
uv run modal run experiment_2/modal_train.py --run-name exp2_no_sync --no-sync-local
```

You can also pull a run on demand after the fact:

```bash
uv run python -m experiment_2.sync_outputs --run-name exp2_sync --once
```

Modal outputs are written under `/mnt/out/experiment_2/` inside the training container and persisted to the configured output volume.

Synced local artifacts include:

- `config.json`
- `metrics.json`
- `metrics.jsonl`
- `best_model.pt`
- `checkpoints/`
- `tensorboard/`

## TensorBoard

For a synced local run:

```bash
uv run tensorboard --logdir experiment_2/outputs/<run_name>/tensorboard
```

Example:

```bash
uv run tensorboard --logdir experiment_2/outputs/exp2_bs128/tensorboard
```

## Resume Training

Epoch checkpoints now store full training state, so you can continue a run from a saved checkpoint.

Local example:

```bash
uv run python -m experiment_2.train --shard-manifest dataset/shard_manifest.csv --run-name exp2_resume --epochs 5 --resume-from experiment_2/outputs/exp2_resume/checkpoints/epoch_003.pt
```

Modal example:

```bash
uv run modal run experiment_2/modal_train.py --run-name exp2_resume --epochs 5 --resume-from /mnt/out/experiment_2/exp2_resume/checkpoints/epoch_003.pt
```

Resume semantics:

- `--epochs` is the total target epoch count for the run
- resuming from `epoch_003.pt` with `--epochs 5` trains epochs `4` and `5`
- use the same `--run-name` to continue writing into the same run directory
