# Experiment 1

This folder contains a local-first baseline for NIH ChestX-ray8 multi-label classification.

## First architecture

- backbone: `ResNet18`
- input size: `224x224`
- input channels: grayscale repeated to 3 channels
- head: single linear layer for multi-label logits
- loss: `BCEWithLogitsLoss` with `pos_weight`

This is intended to be the fastest reasonable baseline to debug locally before moving the same code to Modal.

## Data assumptions

Local subset paths:

- images: `dataset/images/`
- labels: `dataset/Data_Entry_2017_v2020.csv`

The dataset loader filters the CSV down to images that actually exist under the configured image root.

Splits are created by `Patient ID` to reduce leakage across train, validation, and test.

## Recommended workflow

1. install dependencies with `uv sync`
2. run the smoke test
3. run one short local training pass
4. inspect metrics and outputs
5. scale up locally or point the same code at Modal-mounted paths later

## Smoke test

```bash
uv run python -m experiment_1.smoke_test
```

## Minimal local training run

```bash
uv run python -m experiment_1.train --epochs 1 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

## Full local subset training

```bash
uv run python -m experiment_1.train --epochs 5
```

## Useful options

- `--pretrained` to enable ImageNet pretrained weights if downloading model weights is acceptable
- `--batch-size 8` for CPU-safe local runs
- `--image-size 224` as the initial default
- `--data-root /mnt/nih/images --labels-csv /mnt/nih/metadata/Data_Entry_2017_v2020.csv` later on Modal

## Outputs

Training artifacts are written under `experiment_1/outputs/`.

- `run_<timestamp>/metrics.json`
- `run_<timestamp>/metrics.jsonl`
- `run_<timestamp>/config.json`
- `run_<timestamp>/best_model.pt`
- `run_<timestamp>/checkpoints/epoch_*.pt`
- `run_<timestamp>/tensorboard/`

## Notes

- `No Finding` is kept as a class in experiment 1 for simplicity.
- AUROC is reported when a class has both positive and negative examples in the evaluation split.
- If local training is too slow, keep the same architecture and reduce sample counts before changing the model.

## TensorBoard

Each run writes TensorBoard logs under its run directory.

```bash
uv run tensorboard --logdir experiment_1/outputs
```

## Modal training

Run the same experiment against the Modal-mounted NIH volume:

```bash
uv run modal run experiment_1/modal_train.py
```

Example with a named run and pretrained weights:

```bash
uv run modal run experiment_1/modal_train.py --run-name full_resnet18 --pretrained --epochs 3 --batch-size 32 --num-workers 4
```

Modal outputs are written under `/mnt/out/experiment_1/` inside the training container and persisted to the configured output volume.
