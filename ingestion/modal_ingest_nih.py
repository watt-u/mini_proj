from __future__ import annotations

import csv
import io
import json
import re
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
DEFAULT_IMAGES_PER_SHARD = 1024
DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024
MIN_EPHEMERAL_DISK_MIB = 512 * 1024

LOCAL_LABELS_CSV = Path(__file__).resolve().parents[1] / "dataset" / "Data_Entry_2017_v2020.csv"
REMOTE_LABELS_CSV = "/root/nih/Data_Entry_2017_v2020.csv"
SHARD_PATH_PATTERN = re.compile(r"images-(\d+)\.tar$")
MANIFEST_FIELDNAMES = [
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
    "shard_path",
    "member_name",
]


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


def _load_label_index(labels_csv: Path) -> dict[str, dict[str, str]]:
    return {row["image_index"]: row for row in _iter_label_rows(labels_csv)}


def _load_existing_manifest(manifest_path: Path) -> tuple[set[str], int]:
    if not manifest_path.exists():
        return set(), 0

    existing_images: set[str] = set()
    row_count = 0
    with manifest_path.open(newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        for row in reader:
            image_index = row.get("image_index")
            if image_index:
                existing_images.add(image_index)
                row_count += 1
    return existing_images, row_count


def _resolve_next_shard_index(shards_dir: Path) -> int:
    max_index = -1
    for shard_path in shards_dir.glob("images-*.tar"):
        match = SHARD_PATH_PATTERN.search(shard_path.name)
        if match is None:
            continue
        max_index = max(max_index, int(match.group(1)))
    return max_index + 1


@dataclass
class _ShardWriter:
    shards_dir: Path
    images_per_shard: int
    next_shard_index: int

    def __post_init__(self) -> None:
        self.current_shard_count = 0
        self.current_shard_path: Path | None = None
        self.current_archive: tarfile.TarFile | None = None

    def _open_next_shard(self) -> None:
        if self.current_archive is not None:
            self.current_archive.close()
        self.current_shard_path = self.shards_dir / f"images-{self.next_shard_index:06d}.tar"
        self.current_archive = tarfile.open(self.current_shard_path, mode="w")
        self.current_shard_count = 0
        self.next_shard_index += 1

    def add_image(self, image_name: str, payload: bytes) -> tuple[str, str]:
        if self.current_archive is None or self.current_shard_count >= self.images_per_shard:
            self._open_next_shard()

        assert self.current_archive is not None
        assert self.current_shard_path is not None

        tar_info = tarfile.TarInfo(name=image_name)
        tar_info.size = len(payload)
        self.current_archive.addfile(tar_info, io.BytesIO(payload))
        self.current_shard_count += 1
        return str(self.current_shard_path.relative_to(self.shards_dir.parent)), image_name

    def close(self) -> None:
        if self.current_archive is not None:
            self.current_archive.close()
            self.current_archive = None


def _append_manifest_rows(metadata_dir: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return

    shard_manifest_path = metadata_dir / "shard_manifest.csv"
    subset_manifest_path = metadata_dir / "subset_manifest.csv"
    for manifest_path in (shard_manifest_path, subset_manifest_path):
        write_header = not manifest_path.exists()
        with manifest_path.open("a", newline="") as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)


@app.function(
    image=image,
    volumes={VOLUME_MOUNT_PATH: volume},
    timeout=60 * 60 * 6,
    ephemeral_disk=MIN_EPHEMERAL_DISK_MIB,
)
def ingest_subset(
    max_archives: int = DEFAULT_SUBSET_ARCHIVES,
    max_images: int = DEFAULT_MAX_IMAGES,
    images_per_shard: int = DEFAULT_IMAGES_PER_SHARD,
):
    archive_limit = _normalize_limit(max_archives) or len(ARCHIVES)
    image_limit = _normalize_limit(max_images)

    root_dir = Path(VOLUME_MOUNT_PATH)
    shards_dir = root_dir / "shards"
    metadata_dir = root_dir / "metadata"
    tmp_dir = Path("/tmp/nih")
    shards_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    labels_destination = metadata_dir / "Data_Entry_2017_v2020.csv"
    shutil.copy2(REMOTE_LABELS_CSV, labels_destination)

    label_index = _load_label_index(Path(REMOTE_LABELS_CSV))
    existing_images, existing_manifest_rows = _load_existing_manifest(metadata_dir / "shard_manifest.csv")
    shard_writer = _ShardWriter(
        shards_dir=shards_dir,
        images_per_shard=images_per_shard,
        next_shard_index=_resolve_next_shard_index(shards_dir),
    )

    processed_archives: list[dict[str, int | str]] = []
    total_new_images = 0
    skipped_missing_labels = 0

    try:
        for archive in ARCHIVES[:archive_limit]:
            remaining = None if image_limit is None else max(image_limit - total_new_images, 0)
            if remaining == 0:
                break

            local_archive = tmp_dir / archive.name
            _download_archive(archive.url, local_archive)

            extracted = 0
            skipped_existing = 0
            manifest_rows: list[dict[str, str]] = []
            with tarfile.open(local_archive, mode="r:gz") as source_archive:
                for member in source_archive:
                    if remaining is not None and extracted >= remaining:
                        break
                    if not member.isfile():
                        continue

                    image_name = Path(member.name).name
                    if not image_name.endswith(".png"):
                        continue
                    if image_name in existing_images:
                        skipped_existing += 1
                        continue

                    label_row = label_index.get(image_name)
                    if label_row is None:
                        skipped_missing_labels += 1
                        continue

                    extracted_file = source_archive.extractfile(member)
                    if extracted_file is None:
                        continue

                    with extracted_file:
                        payload = extracted_file.read()

                    shard_path, member_name = shard_writer.add_image(image_name=image_name, payload=payload)
                    manifest_rows.append(
                        {
                            **label_row,
                            "image_path": f"{shard_path}::{member_name}",
                            "finding_labels_list": ";".join(
                                label.strip() for label in label_row["finding_labels"].split("|") if label.strip()
                            ),
                            "shard_path": shard_path,
                            "member_name": member_name,
                        }
                    )
                    existing_images.add(image_name)
                    extracted += 1

            _append_manifest_rows(metadata_dir, manifest_rows)
            local_archive.unlink(missing_ok=True)

            total_new_images += extracted
            processed_archives.append(
                {
                    "archive_name": archive.name,
                    "extracted": extracted,
                    "skipped_existing": skipped_existing,
                }
            )
            volume.commit()
    finally:
        shard_writer.close()

    volume.commit()

    _, final_manifest_rows = _load_existing_manifest(metadata_dir / "shard_manifest.csv")
    final_shard_count = sum(1 for _ in shards_dir.glob("images-*.tar"))
    result = {
        "volume_name": VOLUME_NAME,
        "volume_path": VOLUME_MOUNT_PATH,
        "requested_archives": archive_limit,
        "requested_max_images": image_limit,
        "images_per_shard": images_per_shard,
        "processed_archives": processed_archives,
        "new_images_written": total_new_images,
        "final_image_count": final_manifest_rows,
        "final_shard_count": final_shard_count,
        "manifest_rows": final_manifest_rows,
        "images_without_labels": skipped_missing_labels,
        "existing_manifest_rows": existing_manifest_rows,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


@app.local_entrypoint()
def main(
    max_archives: int = DEFAULT_SUBSET_ARCHIVES,
    max_images: int = DEFAULT_MAX_IMAGES,
    images_per_shard: int = DEFAULT_IMAGES_PER_SHARD,
):
    result = ingest_subset.remote(max_archives=max_archives, max_images=max_images, images_per_shard=images_per_shard)
    print(json.dumps(result, indent=2, sort_keys=True))
