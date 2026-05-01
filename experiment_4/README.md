# Experiment 4

This folder contains a ConvNeXt-based NIH Chest X-ray training stack derived from `experiment_3`.

Compared with `experiment_3`, this experiment changes:

- `ConvNeXt-Base` as the default backbone
- `No Finding` removed from the output head
- asymmetric loss as the fixed default
- AdamW with differential learning rates for backbone vs classifier
- macro AUPRC and per-class average precision tracking
- moderate chest X-ray-safe augmentations with horizontal flip disabled by default

`ConvNeXt-Base` pretraining currently comes from `torchvision`, so this is ImageNet-pretrained unless you later wire in a chest X-ray-specific checkpoint.

## Data assumptions

Local loose-file defaults remain available:

- images: `dataset/images/`
- labels: `dataset/Data_Entry_2017_v2020.csv`

Shard-first Modal paths:

- shard manifest: `/mnt/nih/metadata/shard_manifest.csv`
- shard files: `/mnt/nih/shards/images-*.tar`

## Local training entrypoint

```bash
uv run python -m experiment_4.train --help
```

## Modal training

```bash
uv run modal run experiment_4/modal_train.py
```

Example run:

```bash
uv run modal run experiment_4/modal_train.py --run-name exp4_convnext_base --batch-size 32 --num-workers 16 --epochs 12 --pretrained --amp --image-size 320 --backbone convnext_base
```

## Sync outputs after the fact

```bash
uv run python -m experiment_4.sync_outputs --run-name exp4_convnext_base --once
```

## TensorBoard

```bash
uv run tensorboard --logdir experiment_4/outputs/<run_name>/tensorboard
```

## Grad-CAM Explanation

```bash
uv run python -m experiment_4.gradcam --run-name <run_name>
```

## Resume Training

Resume only from numbered training checkpoints, not from `best_model.pt`.

Local:

```bash
uv run python -m experiment_4.train --run-name <run_name> --epochs 12 --resume-from experiment_4/outputs/<run_name>/checkpoints/epoch_009.pt
```

Modal:

```bash
uv run modal run experiment_4/modal_train.py --run-name <run_name> --epochs 12 --resume-from /mnt/out/experiment_4/<run_name>/checkpoints/epoch_009.pt
```
