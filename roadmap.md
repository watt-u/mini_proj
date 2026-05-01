# Roadmap

## Session summary

This session set up a first-pass ingestion workflow for the NIH Chest X-ray dataset so the data can be pulled from NIH Box links into a Modal `Volume v2` for cloud training.

## What was implemented

- added `ingestion/modal_ingest_nih.py`
- added `ingestion/README.md`
- added `modal` as a project dependency in `pyproject.toml`
- refreshed `uv.lock`

## Ingestion workflow

The ingestion script currently:

- uses hard-coded NIH Box direct-download archive links
- creates or reuses a Modal `Volume v2` named `nih-chestxray`
- downloads archive files inside Modal into `/tmp/nih`
- extracts PNG images into `/mnt/nih/images`
- copies `dataset/Data_Entry_2017_v2020.csv` into `/mnt/nih/metadata`
- builds `/mnt/nih/metadata/subset_manifest.csv`
- commits the volume after each processed archive

## Validation completed in this session

The subset ingestion was run successfully with one archive.

- processed `images_001.tar.gz`
- extracted `4999` images
- generated `4999` manifest rows
- found `0` extracted images without labels

This confirms:

- NIH Box direct-download links work from Modal
- Modal `Volume v2` writes and commits work for this dataset
- the CSV label join works for the extracted subset

## Current data layout in Modal

```text
/mnt/nih/
  images/
  metadata/
    Data_Entry_2017_v2020.csv
    subset_manifest.csv
```

## Commands used

Install dependencies:

```bash
uv sync
```

Run the default subset import:

```bash
uv run modal run ingestion/modal_ingest_nih.py
```

Run a larger validation subset:

```bash
uv run modal run ingestion/modal_ingest_nih.py --max-archives 2 --max-images 12000
```

Run the full import:

```bash
uv run modal run ingestion/modal_ingest_nih.py --max-archives 12 --max-images 0
```

## Things to know

### 1. Keep original images in the main volume

Do not replace the original PNG images with resized versions in the primary dataset volume.

Reasons:

- original images preserve the most information
- training resolution may change later
- different models may want different resize pipelines
- resizing is irreversible

### 2. Resize during training first

The recommended first training pass is:

- read original images from the Modal volume
- resize in the training dataloader or transform pipeline
- measure dataloader throughput and GPU utilization

If training becomes input-bound, then add a second preprocessing stage that writes resized derivatives.

### 3. If resized copies are needed later

Prefer writing them to a separate location rather than overwriting originals.

Examples:

- `/mnt/nih_resized/images_224/`
- `/mnt/nih_resized/images_320/`
- `/mnt/nih_resized/images_512/`

### 4. Reruns are incremental at the file level

The ingestion script skips image files that already exist in the volume, so rerunning the job should continue safely across archives.

### 5. Temporary download behavior

Archives are downloaded into `/tmp` first and then extracted into the volume. This is intentional and matches Modal guidance for large dataset ingestion.

### 6. Modal disk sizing

The ingestion function uses the minimum allowed Modal ephemeral disk request that passed validation in this session.

## Suggested next steps

1. Run a two-archive validation import.
2. If that passes, ingest all 12 archives.
3. Build the training pipeline against `/mnt/nih/images` and the generated manifest.
4. Measure whether on-the-fly resizing is fast enough.
5. Only add a resized derivative dataset if training throughput requires it.
