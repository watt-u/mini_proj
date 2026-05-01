Use `uv` for dependency management and execution; the repo expects Python `3.12` and the local env at `.venv`.
Do not guess lint/typecheck/test commands. This repo has no CI workflows and no repo-local `pytest`, `ruff`, `mypy`, `pyright`, or pre-commit config. Verify changes with the relevant script entrypoints instead.
## Repo Structure
- `ingestion/modal_ingest_nih.py`: Modal ingestion app. Creates/reuses volume `nih-chestxray`, mounts it at `/mnt/nih`, copies `dataset/Data_Entry_2017_v2020.csv` into `/mnt/nih/metadata/`, and writes `subset_manifest.csv`.
- `data_exploration/`: local metadata profiling + chart rendering, plus Modal image profiling. Local outputs go to `data_exploration/outputs/{summaries,charts}`. Modal outputs go to volume `nih-data-exploration-outputs` under `/mnt/out/data_exploration/...`.
- `experiment_1/`: baseline multi-label training. Local defaults read `dataset/images` and `dataset/Data_Entry_2017_v2020.csv`. Modal training reads from volume `nih-chestxray` and persists outputs to volume `nih-training-outputs` under `/mnt/out/experiment_1`.
## Commands
- Install deps: `uv sync`
- Local smoke test: `uv run python -m experiment_1.smoke_test`
- Short local training check: `uv run python -m experiment_1.train --epochs 1 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128`
- TensorBoard on local runs: `uv run tensorboard --logdir experiment_1/outputs`
- Local metadata summaries: `uv run python -m data_exploration.profile_metadata`
- Local charts from summaries: `uv run python -m data_exploration.plot_charts`
- Modal ingestion subset: `uv run modal run ingestion/modal_ingest_nih.py`
- Modal ingestion full dataset: `uv run modal run ingestion/modal_ingest_nih.py --max-archives 12 --max-images 0`
- Modal image profiling: `uv run modal run data_exploration/profile_modal_images.py --sample-size 1024 --seed 42 --output-subdir sample_1024`
- Modal training: `uv run modal run experiment_1/modal_train.py`
## Important Behaviors
- Local training/exploration assume the dataset already exists under ignored paths in `dataset/`; `experiment_1` will fail if `dataset/images` has no PNGs matching the CSV.
- `experiment_1.dataset.create_datasets()` uses `GroupShuffleSplit` on `patient_id`; preserve that unless the task explicitly changes leakage behavior.
- `No Finding` is kept as a normal class in `experiment_1`.
- `--pretrained` enables `torchvision` ResNet18 weights download; avoid assuming offline-safe behavior when that flag is on.
- Modal training copies all mounted PNGs into `/tmp/nih_cache` before training for faster reads; if you change data access, check `experiment_1/modal_train.py` first.
## Modal Output Inspection
- List persisted training artifacts: `uv run modal volume ls nih-training-outputs /experiment_1/<run_name>`
- Download a run locally: `uv run modal volume get nih-training-outputs /experiment_1/<run_name> experiment_1/outputs/<run_name>`