from __future__ import annotations

import io
import re
import tarfile
from pathlib import Path

from PIL import Image


SHARD_PATH_PATTERN = re.compile(r"images-(\d+)\.tar$")


def build_image_uri(shard_path: str | Path, member_name: str) -> str:
    return f"{shard_path}::{member_name}"


def parse_shard_index(shard_path: str | Path) -> int | None:
    match = SHARD_PATH_PATTERN.search(Path(shard_path).name)
    if match is None:
        return None
    return int(match.group(1))


class ShardArchiveCache:
    def __init__(self) -> None:
        self._archives: dict[Path, tarfile.TarFile] = {}

    def _get_archive(self, shard_path: Path) -> tarfile.TarFile:
        archive = self._archives.get(shard_path)
        if archive is None:
            archive = tarfile.open(shard_path, mode="r")
            self._archives[shard_path] = archive
        return archive

    def open_image(self, shard_path: Path, member_name: str) -> Image.Image:
        archive = self._get_archive(shard_path)
        extracted = archive.extractfile(member_name)
        if extracted is None:
            raise FileNotFoundError(f"Missing member {member_name} in shard {shard_path}")
        with extracted:
            payload = extracted.read()
        return Image.open(io.BytesIO(payload))

    def close(self) -> None:
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()
