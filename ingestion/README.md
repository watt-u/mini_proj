# NIH Ingestion

This folder contains a subset-first Modal ingestion script for loading the NIH Chest X-ray archives from Box into a Modal `Volume v2`.

## What it does

- uses hard-coded NIH Box direct-download links
- downloads archives in Modal, not from your laptop
- extracts PNG images into a Modal volume
- copies `dataset/Data_Entry_2017_v2020.csv` into the volume
- builds `metadata/subset_manifest.csv` for the extracted subset

## Volume layout

```text
/mnt/nih/
  images/
  metadata/
    Data_Entry_2017_v2020.csv
    subset_manifest.csv
```

## Install dependencies with uv

```bash
uv sync
```

## Run a small subset import

This starts with one archive and caps extraction at 5,000 images.

```bash
uv run modal run ingestion/modal_ingest_nih.py
```

## Override the subset size

```bash
uv run modal run ingestion/modal_ingest_nih.py --max-archives 2 --max-images 8000
```

Set `--max-images 0` to disable the image cap.

## Scale to the full dataset

Once the subset run looks good, ingest all 12 archives.

```bash
uv run modal run ingestion/modal_ingest_nih.py --max-archives 12 --max-images 0
```

## Notes

- the script creates or reuses the Modal volume named `nih-chestxray`
- duplicate image names are skipped, so reruns are incremental at the file level
- downloads land in `/tmp` first, then extracted files are written to the volume
