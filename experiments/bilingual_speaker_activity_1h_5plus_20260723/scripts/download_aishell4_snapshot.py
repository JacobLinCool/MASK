#!/usr/bin/env python3
"""Download the frozen AISHELL-4 custom development/training partition."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download


REVISION = "711b0da412cc91f52ad7be1d07fe4e639ae0a659"
REPOSITORY = "AISHELL/AISHELL-4"
ALLOW_PATTERNS = (
    "train_L/wav/*_R001S*.flac",
    "train_L/TextGrid/*_R001S*.rttm",
    "test/wav/*_R003S*.flac",
    "test/wav/*_R004S*.flac",
    "test/TextGrid/*_R003S*.rttm",
    "test/TextGrid/*_R004S*.rttm",
)
SOURCE_PARTITIONS = {
    "train_L": frozenset({"R001"}),
    "test": frozenset({"R003", "R004"}),
}


class DownloadError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_freeze(path: Path, payload: dict[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    freeze_path = output / "DOWNLOAD_FREEZE.json"
    if freeze_path.exists():
        raise DownloadError(f"snapshot is already frozen: {freeze_path}")
    resolved = Path(
        snapshot_download(
            repo_id=REPOSITORY,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=list(ALLOW_PATTERNS),
            local_dir=output,
        )
    ).resolve()
    if resolved != output:
        raise DownloadError(f"snapshot resolved to unexpected path: {resolved}")
    audio: list[Path] = []
    references: list[Path] = []
    for source_partition, rooms in SOURCE_PARTITIONS.items():
        partition_audio = sorted((output / source_partition / "wav").glob("*.flac"))
        partition_references = sorted(
            (output / source_partition / "TextGrid").glob("*.rttm")
        )
        if not partition_audio or len(partition_audio) != len(partition_references):
            raise DownloadError(
                f"AISHELL-4 {source_partition} audio/RTTM download is incomplete"
            )
        if {path.stem for path in partition_audio} != {
            path.stem for path in partition_references
        }:
            raise DownloadError(
                f"AISHELL-4 {source_partition} audio/RTTM stems are not one-to-one"
            )
        if any(
            not any(room in path.name for room in rooms)
            for path in partition_audio + partition_references
        ):
            raise DownloadError(
                f"AISHELL-4 {source_partition} contains a room outside its frozen use"
            )
        audio.extend(partition_audio)
        references.extend(partition_references)
    if any("R002" in path.name for path in audio + references):
        raise DownloadError("download unexpectedly contains frozen R002 holdout")
    files = audio + references
    observed_rooms = {
        room
        for room in ("R001", "R003", "R004")
        if any(room in path.name for path in files)
    }
    if observed_rooms != {"R001", "R003", "R004"}:
        raise DownloadError("download does not contain every frozen eligible room")
    expected_paths = {path.relative_to(output) for path in files}
    metadata_paths = {
        path.relative_to(output)
        for path in output.rglob("*")
        if path.is_file()
        and path.relative_to(output).parts[:2] == (".cache", "huggingface")
    }
    actual_data_paths = {
        path.relative_to(output)
        for path in output.rglob("*")
        if path.is_file()
        and path != freeze_path
        and path.relative_to(output) not in metadata_paths
    }
    if actual_data_paths != expected_paths:
        raise DownloadError("AISHELL-4 snapshot contains unexpected data files")
    freeze = {
        "schemaVersion": 1,
        "repository": REPOSITORY,
        "revision": REVISION,
        "source": "https://www.openslr.org/111/",
        "license": "CC BY-SA 4.0",
        "developmentRooms": ["R001"],
        "trainingRooms": ["R003", "R004"],
        "excludedRooms": ["R002"],
        "partitionUse": {
            "train_L/R001": "development",
            "test/R003,R004": "training",
        },
        "files": [
            {
                "path": str(path.relative_to(output)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        ],
    }
    write_freeze(freeze_path, freeze)
    print(json.dumps(freeze, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (DownloadError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
