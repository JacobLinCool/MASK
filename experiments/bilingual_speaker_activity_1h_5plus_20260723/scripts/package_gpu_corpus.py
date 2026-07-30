#!/usr/bin/env python3
"""Create an append-only, portable, hash-frozen GPU corpus bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
SPLITS = frozenset({"train", "development", "holdout"})


class PackagingError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_source(value: object, manifest: Path, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise PackagingError(f"{field} must be a non-empty path")
    path = Path(value)
    if not path.is_absolute():
        path = manifest.parent / path
    path = path.resolve()
    if not path.is_file():
        raise PackagingError(f"{field} does not exist: {path}")
    return path


def package(manifest: Path, output: Path, included_splits: frozenset[str]) -> None:
    manifest = manifest.resolve()
    output = output.resolve()
    if not included_splits or not included_splits <= SPLITS:
        raise PackagingError("included_splits must be a non-empty subset of known splits")
    if output.exists():
        raise PackagingError(f"output already exists: {output}")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if not rows:
        raise PackagingError("corpus manifest is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    packaged_rows: list[dict[str, object]] = []
    inventory: list[dict[str, object]] = []
    ids: set[str] = set()
    try:
        (temporary / "audio").mkdir()
        (temporary / "rttm").mkdir()
        excluded_recording_count = 0
        for line_number, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                raise PackagingError(f"line {line_number}: expected an object")
            split = row.get("split")
            if split not in SPLITS:
                raise PackagingError(f"line {line_number}: invalid split")
            if split not in included_splits:
                excluded_recording_count += 1
                continue
            recording_id = row.get("recording_id")
            if not isinstance(recording_id, str) or not SAFE_ID.fullmatch(recording_id):
                raise PackagingError(f"line {line_number}: unsafe recording_id")
            if recording_id in ids:
                raise PackagingError(f"duplicate recording_id: {recording_id}")
            ids.add(recording_id)
            source_audio = resolve_source(row.get("audio_path"), manifest, "audio_path")
            source_rttm = resolve_source(row.get("rttm_path"), manifest, "rttm_path")
            if source_audio.suffix.lower() != ".wav" or source_rttm.suffix.lower() != ".rttm":
                raise PackagingError(f"{recording_id}: expected WAV and RTTM inputs")
            relative_audio = Path("audio") / f"{recording_id}.wav"
            relative_rttm = Path("rttm") / f"{recording_id}.rttm"
            os.link(source_audio, temporary / relative_audio)
            os.link(source_rttm, temporary / relative_rttm)
            packaged = dict(row)
            packaged["audio_path"] = str(relative_audio)
            packaged["rttm_path"] = str(relative_rttm)
            packaged_rows.append(packaged)
            inventory.append(
                {
                    "recordingId": recording_id,
                    "language": row.get("language"),
                    "split": split,
                    "audioSHA256": sha256(source_audio),
                    "rttmSHA256": sha256(source_rttm),
                }
            )

        if not inventory:
            raise PackagingError("no recordings match included_splits")

        corpus_bytes = (
            "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in packaged_rows
            )
        ).encode()
        (temporary / "corpus.jsonl").write_bytes(corpus_bytes)
        freeze = {
            "schemaVersion": 2,
            "sourceManifestSHA256": sha256(manifest),
            "portableManifestSHA256": hashlib.sha256(corpus_bytes).hexdigest(),
            "recordingCount": len(inventory),
            "excludedRecordingCount": excluded_recording_count,
            "includedSplits": sorted(included_splits),
            "containsHoldout": "holdout" in included_splits,
            "records": inventory,
        }
        (temporary / "BUNDLE_FREEZE.json").write_text(
            json.dumps(freeze, indent=2, sort_keys=True) + "\n"
        )
        os.rename(temporary, output)
    except BaseException:
        for path in sorted(temporary.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        if temporary.exists():
            temporary.rmdir()
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-split",
        action="append",
        choices=sorted(SPLITS),
        required=True,
        help="split to package; repeat for multiple splits",
    )
    arguments = parser.parse_args()
    try:
        package(arguments.corpus, arguments.output, frozenset(arguments.include_split))
    except (PackagingError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
