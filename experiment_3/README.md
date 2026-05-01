# Experiment 3

This folder contains a stronger NIH ChestX-ray training stack built on top of the shard-first Modal path from `experiment_2`.

Compared with `experiment_2`, this experiment adds:

- stronger backbones with `DenseNet121` as the default
- stronger train/eval preprocessing tuned for grayscale chest X-rays
- sampled dataset normalization statistics from the training split
- capped class weighting for rare-label stability
- cosine learning-rate scheduling with warmup
- early stopping on validation macro AUROC
- per-class threshold tuning on the validation split

## Data assumptions

Local loose-file defaults remain available:

- images: `dataset/images/`
- labels: `dataset/Data_Entry_2017_v2020.csv`

Shard-first Modal paths:

- shard manifest: `/mnt/nih/metadata/shard_manifest.csv`
- shard files: `/mnt/nih/shards/images-*.tar`

## Smoke test

```bash
uv run python -m experiment_3.smoke_test
```

## Local short training check

```bash
uv run python -m experiment_3.train --epochs 1 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128 --backbone resnet18 --image-size 224
```

## Local shard-manifest training

```bash
uv run python -m experiment_3.train --shard-manifest dataset/shard_manifest.csv --epochs 1 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

## Modal training

```bash
uv run modal run experiment_3/modal_train.py
```

Example higher-throughput run:

```bash
uv run modal run experiment_3/modal_train.py --run-name exp3_densenet320 --batch-size 64 --num-workers 16 --epochs 12 --pretrained --amp --image-size 320 --backbone densenet121
```

## Sync outputs after the fact

```bash
uv run python -m experiment_3.sync_outputs --run-name exp3_densenet320 --once
```

## TensorBoard

```bash
uv run tensorboard --logdir experiment_3/outputs/<run_name>/tensorboard
```

## Grad-CAM Explanation

Generate one automatic sample from a split and save a visual summary that shows the processed X-ray, Grad-CAM heatmap, model predictions, and ground-truth labels:

```bash
uv run python -m experiment_3.gradcam --run-name <run_name>
```

Useful options:

```bash
uv run python -m experiment_3.gradcam --run-name <run_name> --split val --sample-index 3
uv run python -m experiment_3.gradcam --run-name <run_name> --label Effusion
uv run python -m experiment_3.gradcam --run-name <run_name> --shard-manifest dataset/shard_manifest.csv
```

Outputs are written under `experiment_3/outputs/<run_name>/gradcam/` as a PNG summary plus a JSON sidecar.

## Resume Training

Resume only from numbered training checkpoints, not from `best_model.pt`.

Local:

```bash
uv run python -m experiment_3.train --run-name <run_name> --epochs 12 --resume-from experiment_3/outputs/<run_name>/checkpoints/epoch_009.pt
```

Modal:

```bash
uv run modal run experiment_3/modal_train.py --run-name <run_name> --epochs 12 --resume-from /mnt/out/experiment_3/<run_name>/checkpoints/epoch_009.pt
```
