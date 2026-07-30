#!/usr/bin/env python3
"""Package exactly six one-hour holdout audios without reference metadata."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from holdout_inference_contract import (
    ARCHITECTURE_ID,
    REQUIRED_DURATION_SECONDS,
    HoldoutContractError,
    canonical_jsonl,
    sha256,
    validate_manifest,
)


class PackagingError(HoldoutContractError):
    pass


def package(manifest: Path, output: Path) -> None:
    manifest = manifest.resolve()
    output = output.resolve()
    if output.exists():
        raise PackagingError(f"output already exists: {output}")
    rows, source_audio = validate_manifest(
        manifest, require_relative_audio=False
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        audio_directory = temporary / "audio"
        audio_directory.mkdir()
        portable_rows: list[dict[str, object]] = []
        records: list[dict[str, object]] = []
        for row, source in zip(rows, source_audio, strict=True):
            recording_id = str(row["recording_id"])
            relative = Path("audio") / f"{recording_id}.wav"
            destination = temporary / relative
            shutil.copyfile(source, destination, follow_symlinks=True)
            portable = {**row, "audio_filepath": relative.as_posix()}
            portable_rows.append(portable)
            records.append(
                {
                    "recordingId": recording_id,
                    "language": row["language"],
                    "durationSeconds": REQUIRED_DURATION_SECONDS,
                    "audioPath": relative.as_posix(),
                    "audioByteCount": destination.stat().st_size,
                    "audioSHA256": sha256(destination),
                }
            )
        portable_rows.sort(
            key=lambda row: (str(row["language"]), str(row["recording_id"]))
        )
        records.sort(
            key=lambda row: (str(row["language"]), str(row["recordingId"]))
        )
        manifest_bytes = canonical_jsonl(portable_rows)
        portable_manifest = temporary / "inference_manifest.jsonl"
        portable_manifest.write_bytes(manifest_bytes)
        freeze = {
            "schemaVersion": 1,
            "architectureId": ARCHITECTURE_ID,
            "recordingCount": 6,
            "containsReferenceRTTM": False,
            "containsReferenceMetadata": False,
            "referenceAvailableAtInference": False,
            "sourceManifestSHA256": sha256(manifest),
            "portableManifestSHA256": sha256(portable_manifest),
            "records": records,
        }
        (temporary / "INFERENCE_FREEZE.json").write_text(
            json.dumps(freeze, indent=2, sort_keys=True) + "\n"
        )
        os.rename(temporary, output)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        package(arguments.manifest, arguments.output)
    except (PackagingError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
