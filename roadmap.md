# Roadmap

## Goal

Train a first reliable multi-label classifier for the NIH ChestX-ray8 dataset using Modal for cloud training, while keeping the workflow reproducible locally and preserving the original image dataset in Modal `Volume v2`.

## Current status

The project now has:

- a working NIH data ingestion flow into Modal `Volume v2`
- a local-first baseline training experiment under `experiment_1/`
- a Modal training wrapper with persisted outputs and TensorBoard logging
- initial throughput diagnostics showing the current full-dataset Modal run is input-pipeline bound rather than GPU bound

## Completed work

### 1. NIH ingestion into Modal Volume v2

Implemented under `ingestion/`.

Files added:

- `ingestion/modal_ingest_nih.py`
- `ingestion/README.md`

What it does:

- uses hard-coded NIH Box direct-download archive links
- creates or reuses a Modal `Volume v2` named `nih-chestxray`
- downloads archives into `/tmp/nih` inside Modal
- extracts PNG files into `/mnt/nih/images`
- copies `dataset/Data_Entry_2017_v2020.csv` into `/mnt/nih/metadata`
- builds a subset manifest for extracted images
- commits the volume after each processed archive

Validated result:

- `images_001.tar.gz` successfully ingested
- `4999` images extracted
- `4999` manifest rows generated
- `0` extracted images missing labels

### 2. Local baseline training pipeline

Implemented under `experiment_1/`.

Files added:

- `experiment_1/__init__.py`
- `experiment_1/config.py`
- `experiment_1/dataset.py`
- `experiment_1/model.py`
- `experiment_1/metrics.py`
- `experiment_1/train.py`
- `experiment_1/smoke_test.py`
- `experiment_1/README.md`

First baseline architecture:

- `ResNet18`
- `224x224` input
- grayscale PNG repeated to 3 channels
- single linear multi-label head
- `BCEWithLogitsLoss(pos_weight=...)`
- patient-level `80/10/10` split using `Patient ID`

Local validation completed:

- smoke test passed
- tiny train/val/test run passed
- outputs written successfully to `experiment_1/outputs/`

### 3. Modal training wrapper with TensorBoard

Implemented in:

- `experiment_1/modal_train.py`

Modal training capabilities now include:

- mount data volume `nih-chestxray` at `/mnt/nih`
- mount output volume `nih-training-outputs` at `/mnt/out`
- persisted run directories under `/mnt/out/experiment_1/<run_name>/`
- TensorBoard event logging
- epoch checkpoints
- final metrics JSON artifacts
- output volume commit after each epoch

Persisted artifacts per run:

- `config.json`
- `metrics.json`
- `metrics.jsonl`
- `best_model.pt`
- `checkpoints/epoch_*.pt`
- `tensorboard/`

### 4. Throughput and observability improvements

The training code has been improved to better support GPU training:

- step-level progress logging during train/val/test
- epoch-start logging
- `pin_memory` for CUDA dataloaders
- `persistent_workers=True` when workers are enabled
- `prefetch_factor=2`
- mixed precision (`--amp`) support on GPU
- non-blocking host-to-device transfers
- channels-last tensors on CUDA
- `torch.backends.cudnn.benchmark = True`

## Current data layout

### Modal data volume

```text
/mnt/nih/
  images/
  metadata/
    Data_Entry_2017_v2020.csv
    subset_manifest.csv
```

### Modal training output volume

```text
/mnt/out/experiment_1/<run_name>/
  best_model.pt
  checkpoints/
  config.json
  metrics.json
  metrics.jsonl
  tensorboard/
```

## What we learned from the first full Modal run

Observed on L4:

- GPU utilization peaked around `22%`
- GPU memory usage was only about `1.9 GB`
- GPU power usage was around `30W`

Interpretation:

- the run is not GPU-compute bound
- the bottleneck is likely image loading, PNG decode, resize, or general CPU/input-pipeline overhead
- switching immediately to a larger GPU would likely waste money without improving throughput much

This is the main reason the training defaults were tuned for higher throughput before recommending a GPU upgrade.

## Current recommended run configuration

For the next full Modal run, the current recommendation is:

- GPU: `L4`
- image size: `224`
- batch size: `128` if it fits, otherwise `64`
- num workers: `8`
- AMP: enabled
- pretrained weights: enabled
- step logging every `50` steps

Example command:

```bash
uv run modal run experiment_1/modal_train.py \
  --run-name full_resnet18_e3_v2 \
  --epochs 3 \
  --batch-size 128 \
  --num-workers 8 \
  --log-every-steps 50 \
  --pretrained \
  --amp
```

Fallback if memory or stability becomes an issue:

```bash
uv run modal run experiment_1/modal_train.py \
  --run-name full_resnet18_e3_v2_bs64 \
  --epochs 3 \
  --batch-size 64 \
  --num-workers 8 \
  --log-every-steps 50 \
  --pretrained \
  --amp
```

## Operating principles

### 1. Keep the original dataset unchanged

Do not overwrite the original NIH PNGs in the main Modal volume.

Reasons:

- preserves maximum image information
- allows future experiments at different image resolutions
- avoids irreversible preprocessing decisions too early

If resized derivative datasets are needed later, write them separately.

Examples:

- `/mnt/nih_resized/images_224/`
- `/mnt/nih_resized/images_320/`
- `/mnt/nih_resized/images_512/`

### 2. Prefer on-the-fly resize first

The current approach is:

- load original images from the Modal volume
- resize in the dataloader
- measure throughput and GPU utilization

Only precompute resized images if repeated experiments show the data pipeline remains the bottleneck.

### 3. Treat performance debugging as a pipeline problem first

When GPU utilization is low:

- increase batch size first
- increase dataloader workers next
- improve data transfer and decode behavior
- only then consider larger GPUs

### 4. Use patient-level splits

Train/val/test splits should continue to be grouped by `Patient ID` to reduce leakage.

## Commands

### Dependency setup

```bash
uv sync
```

### NIH ingestion

Subset import:

```bash
uv run modal run ingestion/modal_ingest_nih.py
```

Larger subset import:

```bash
uv run modal run ingestion/modal_ingest_nih.py --max-archives 2 --max-images 12000
```

Full import:

```bash
uv run modal run ingestion/modal_ingest_nih.py --max-archives 12 --max-images 0
```

### Local experiment 1

Smoke test:

```bash
uv run python -m experiment_1.smoke_test
```

Short local debug run:

```bash
uv run python -m experiment_1.train --epochs 1 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

TensorBoard locally:

```bash
uv run tensorboard --logdir experiment_1/outputs
```

### Modal experiment 1

Warmup run:

```bash
uv run modal run experiment_1/modal_train.py \
  --run-name warmup_2k \
  --epochs 1 \
  --batch-size 16 \
  --num-workers 4 \
  --max-train-samples 2048 \
  --max-val-samples 512 \
  --max-test-samples 512 \
  --pretrained
```

Recommended next full run:

```bash
uv run modal run experiment_1/modal_train.py \
  --run-name full_resnet18_e3_v2 \
  --epochs 3 \
  --batch-size 128 \
  --num-workers 8 \
  --log-every-steps 50 \
  --pretrained \
  --amp
```

### Inspect persisted Modal outputs

List run artifacts:

```bash
uv run modal volume ls nih-training-outputs /experiment_1/full_resnet18_e3_v2
```

Download a run locally:

```bash
uv run modal volume get nih-training-outputs /experiment_1/full_resnet18_e3_v2 experiment_1/outputs/full_resnet18_e3_v2
```

Launch TensorBoard on downloaded logs:

```bash
uv run tensorboard --logdir experiment_1/outputs/full_resnet18_e3_v2/tensorboard
```

## Immediate next steps

### Phase 1: finish verifying full-data training throughput

1. Stop the current low-utilization full run if it is still active.
2. Relaunch with larger batch size and updated dataloader defaults.
3. Confirm that step-level logs appear during epoch 1.
4. Check whether GPU utilization and power move materially higher.

Success criteria:

- significantly higher GPU utilization than `22%`
- higher GPU memory usage than `1.9 GB`
- `epoch_001.pt` appears in the output volume in a reasonable amount of time

### Phase 2: establish a trustworthy first baseline

1. Complete a `3`-epoch full-dataset run.
2. Pull down `metrics.json`, `metrics.jsonl`, and TensorBoard logs.
3. Review:
   - train loss
   - val loss
   - val macro AUROC
   - per-class AUROC
4. Save the best checkpoint as the first baseline artifact.

### Phase 3: decide whether preprocessing is necessary

If GPU utilization remains low after the dataloader and batch-size changes:

1. consider a second-stage preprocessing pipeline
2. generate resized derivative datasets or shards
3. benchmark training against those derivatives

### Phase 4: second model iteration

Once the first baseline is stable:

1. try `DenseNet121`
2. optionally increase image size to `320`
3. compare metrics and throughput against `ResNet18`

## Deferred work

Not yet implemented:

- live TensorBoard served directly from Modal
- explicit Modal preflight dataset validation function
- per-batch GPU metric logging from inside the container
- threshold tuning for multi-label prediction
- resized derivative dataset generation
- second architecture experiments such as `DenseNet121`

## Decision summary

Current decision path:

- keep original images in Modal volume
- keep `ResNet18` as experiment 1 baseline
- continue using `L4` for now
- optimize input pipeline before upgrading GPU
- use TensorBoard plus persisted JSON artifacts for monitoring
