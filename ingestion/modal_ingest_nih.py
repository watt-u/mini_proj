from __future__ import annotations

import csv
import json
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import modal


APP_NAME = "nih-chestxray-ingestion"
VOLUME_NAME = "nih-chestxray"
VOLUME_MOUNT_PATH = "/mnt/nih"
DEFAULT_SUBSET_ARCHIVES = 1
DEFAULT_MAX_IMAGES = 5000
DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024
MIN_EPHEMERAL_DISK_MIB = 512 * 1024

LOCAL_LABELS_CSV = Path(__file__).resolve().parents[1] / "dataset" / "Data_Entry_2017_v2020.csv"
REMOTE_LABELS_CSV = "/root/nih/Data_Entry_2017_v2020.csv"


@dataclass(frozen=True)
class ArchiveSpec:
    name: str
    url: str


ARCHIVES = [
    ArchiveSpec("images_001.tar.gz", "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz"),
    ArchiveSpec("images_002.tar.gz", "https://nihcc.box.com/shared/static/i28rlmbvmfjbl8p2n3ril0pptcmcu9d1.gz"),
    ArchiveSpec("images_003.tar.gz", "https://nihcc.box.com/shared/static/f1t00wrtdk94satdfb9olcolqx20z2jp.gz"),
    ArchiveSpec("images_004.tar.gz", "https://nihcc.box.com/shared/static/0aowwzs5lhjrceb3qp67ahp0rd1l1etg.gz"),
    ArchiveSpec("images_005.tar.gz", "https://nihcc.box.com/shared/static/v5e3goj22zr6h8tzualxfsqlqaygfbsn.gz"),
    ArchiveSpec("images_006.tar.gz", "https://nihcc.box.com/shared/static/asi7ikud9jwnkrnkj99jnpfkjdes7l6l.gz"),
    ArchiveSpec("images_007.tar.gz", "https://nihcc.box.com/shared/static/jn1b4mw4n6lnh74ovmcjb8y48h8xj07n.gz"),
    ArchiveSpec("images_008.tar.gz", "https://nihcc.box.com/shared/static/tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j.gz"),
    ArchiveSpec("images_009.tar.gz", "https://nihcc.box.com/shared/static/upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj.gz"),
    ArchiveSpec("images_010.tar.gz", "https://nihcc.box.com/shared/static/l6nilvfa9cg3s28tqv1qc1olm3gnz54p.gz"),
    ArchiveSpec("images_011.tar.gz", "https://nihcc.box.com/shared/static/hhq8fkdgvcari67vfhs7ppg2w6ni4jze.gz"),
    ArchiveSpec("images_012.tar.gz", "https://nihcc.box.com/shared/static/ioqwiy20ihqwyr8pf4c24eazhh281pbu.gz"),
]


app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.12").add_local_file(
    str(LOCAL_LABELS_CSV),
    REMOTE_LABELS_CSV,
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _normalize_limit(value: int) -> int | None:
    return value if value > 0 else None


def _download_archive(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "modal-nih-ingestion/1.0"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as output_file:
        while True:
            chunk = response.read(DOWNLOAD_CHUNK_SIZE)
            if not chunk:
                break
            output_file.write(chunk)


def _extract_archive(archive_path: Path, output_dir: Path, max_new_images: int | None) -> dict[str, int]:
    extracted = 0
    skipped_existing = 0

    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            if max_new_images is not None and extracted >= max_new_images:
                break
            if not member.isfile():
                continue

            image_name = Path(member.name).name
            if not image_name.endswith(".png"):
                continue

            destination = output_dir / image_name
            if destination.exists():
                skipped_existing += 1
                continue

            extracted_file = archive.extractfile(member)
            if extracted_file is None:
                continue

            with extracted_file, destination.open("wb") as output_file:
                shutil.copyfileobj(extracted_file, output_file)
            extracted += 1

    return {
        "extracted": extracted,
        "skipped_existing": skipped_existing,
    }


def _iter_label_rows(labels_csv: Path):
    with labels_csv.open(newline="") as csv_file:
        reader = csv.reader(csv_file)
        next(reader, None)
        for row in reader:
            if len(row) < 11:
                continue
            yield {
                "image_index": row[0],
                "finding_labels": row[1],
                "follow_up": row[2],
                "patient_id": row[3],
                "patient_age": row[4],
                "patient_sex": row[5],
                "view_position": row[6],
                "original_width": row[7],
                "original_height": row[8],
                "pixel_spacing_x": row[9],
                "pixel_spacing_y": row[10],
            }


def _build_subset_manifest(labels_csv: Path, images_dir: Path, metadata_dir: Path) -> dict[str, int]:
    image_names = {path.name for path in images_dir.glob("*.png")}
    manifest_path = metadata_dir / "subset_manifest.csv"
    missing_labels = 0
    matched_rows = 0

    with manifest_path.open("w", newline="") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=[
                "image_index",
                "image_path",
                "finding_labels",
                "finding_labels_list",
                "follow_up",
                "patient_id",
                "patient_age",
                "patient_sex",
                "view_position",
                "original_width",
                "original_height",
                "pixel_spacing_x",
                "pixel_spacing_y",
            ],
        )
        writer.writeheader()

        matched_images = set()
        for row in _iter_label_rows(labels_csv):
            image_index = row["image_index"]
            if image_index not in image_names:
                continue

            matched_images.add(image_index)
            matched_rows += 1
            writer.writerow(
                {
                    **row,
                    "image_path": f"images/{image_index}",
                    "finding_labels_list": ";".join(
                        label.strip() for label in row["finding_labels"].split("|") if label.strip()
                    ),
                }
            )

    missing_labels = len(image_names - matched_images)
    return {
        "manifest_rows": matched_rows,
        "images_without_labels": missing_labels,
    }


@app.function(
    image=image,
    volumes={VOLUME_MOUNT_PATH: volume},
    timeout=60 * 60 * 6,
    ephemeral_disk=MIN_EPHEMERAL_DISK_MIB,
)
def ingest_subset(max_archives: int = DEFAULT_SUBSET_ARCHIVES, max_images: int = DEFAULT_MAX_IMAGES):
    archive_limit = _normalize_limit(max_archives) or len(ARCHIVES)
    image_limit = _normalize_limit(max_images)

    root_dir = Path(VOLUME_MOUNT_PATH)
    images_dir = root_dir / "images"
    metadata_dir = root_dir / "metadata"
    tmp_dir = Path("/tmp/nih")
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    labels_destination = metadata_dir / "Data_Entry_2017_v2020.csv"
    shutil.copy2(REMOTE_LABELS_CSV, labels_destination)

    processed_archives: list[dict[str, int | str]] = []
    total_extracted = 0

    for archive in ARCHIVES[:archive_limit]:
        remaining = None if image_limit is None else max(image_limit - total_extracted, 0)
        if remaining == 0:
            break

        local_archive = tmp_dir / archive.name
        _download_archive(archive.url, local_archive)
        archive_stats = _extract_archive(local_archive, images_dir, remaining)
        local_archive.unlink(missing_ok=True)

        total_extracted += archive_stats["extracted"]
        processed_archives.append(
            {
                "archive_name": archive.name,
                **archive_stats,
            }
        )
        volume.commit()

    manifest_stats = _build_subset_manifest(Path(REMOTE_LABELS_CSV), images_dir, metadata_dir)
    volume.commit()

    final_image_count = sum(1 for _ in images_dir.glob("*.png"))
    result = {
        "volume_name": VOLUME_NAME,
        "volume_path": VOLUME_MOUNT_PATH,
        "requested_archives": archive_limit,
        "requested_max_images": image_limit,
        "processed_archives": processed_archives,
        "final_image_count": final_image_count,
        **manifest_stats,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


@app.local_entrypoint()
def main(max_archives: int = DEFAULT_SUBSET_ARCHIVES, max_images: int = DEFAULT_MAX_IMAGES):
    result = ingest_subset.remote(max_archives=max_archives, max_images=max_images)
    print(json.dumps(result, indent=2, sort_keys=True))
