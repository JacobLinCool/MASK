#!/usr/bin/env python3
"""Validate a bilingual corpus and emit leak-resistant speaker-activity manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


LANGUAGES = {"zh", "en"}
SPLITS = {"train", "development", "holdout"}
MINIMUM_HOLDOUTS_PER_LANGUAGE = 3


class CorpusError(ValueError):
    pass


@dataclass(frozen=True)
class RTTMSegment:
    speaker_id: str
    start: float
    end: float


@dataclass(frozen=True)
class Recording:
    recording_id: str
    language: str
    split: str
    group_id: str
    speaker_namespace: str
    audio_path: Path
    rttm_path: Path
    duration_seconds: float
    speaker_ids: tuple[str, ...]
    rttm_segments: tuple[RTTMSegment, ...]
    audio_sha256: str
    rttm_sha256: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_wav(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as source:
            properties = (
                source.getnchannels(),
                source.getsampwidth(),
                source.getframerate(),
                source.getcomptype(),
            )
            if properties != (1, 2, 16000, "NONE"):
                raise CorpusError(
                    f"{path}: expected mono 16 kHz signed-16 PCM WAV, got {properties}"
                )
            return source.getnframes() / source.getframerate()
    except (wave.Error, EOFError) as error:
        raise CorpusError(f"{path}: invalid WAV: {error}") from error


def read_rttm(path: Path, duration_seconds: float) -> list[RTTMSegment]:
    segments: list[RTTMSegment] = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            raise CorpusError(f"{path}:{line_number}: invalid RTTM row")
        try:
            start = float(fields[3])
            segment_duration = float(fields[4])
        except ValueError as error:
            raise CorpusError(f"{path}:{line_number}: invalid RTTM time") from error
        end = start + segment_duration
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
            or end > duration_seconds + 0.01
            or not fields[7]
        ):
            raise CorpusError(f"{path}:{line_number}: RTTM interval outside audio")
        segments.append(RTTMSegment(fields[7], start, min(end, duration_seconds)))
    if not segments:
        raise CorpusError(f"{path}: RTTM contains no speech")
    return segments


def resolve_path(value: object, base: Path, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise CorpusError(f"{field} must be a non-empty path")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise CorpusError(f"{field} does not exist: {path}")
    return path


def parse_record(raw: object, base: Path, line_number: int) -> Recording:
    if not isinstance(raw, dict):
        raise CorpusError(f"line {line_number}: expected JSON object")

    def required_text(field: str) -> str:
        value = raw.get(field)
        if not isinstance(value, str) or not value.strip():
            raise CorpusError(f"line {line_number}: {field} must be non-empty")
        return value.strip()

    recording_id = required_text("recording_id")
    language = required_text("language")
    split = required_text("split")
    if language not in LANGUAGES:
        raise CorpusError(f"{recording_id}: language must be zh or en")
    if split not in SPLITS:
        raise CorpusError(f"{recording_id}: invalid split {split}")
    audio_path = resolve_path(raw.get("audio_path"), base, "audio_path")
    rttm_path = resolve_path(raw.get("rttm_path"), base, "rttm_path")
    duration = read_wav(audio_path)
    rttm = read_rttm(rttm_path, duration)
    return Recording(
        recording_id=recording_id,
        language=language,
        split=split,
        group_id=required_text("group_id"),
        speaker_namespace=required_text("speaker_namespace"),
        audio_path=audio_path,
        rttm_path=rttm_path,
        duration_seconds=duration,
        speaker_ids=tuple(sorted({segment.speaker_id for segment in rttm})),
        rttm_segments=tuple(rttm),
        audio_sha256=sha256(audio_path),
        rttm_sha256=sha256(rttm_path),
    )


def load_corpus(path: Path, required_splits: frozenset[str]) -> list[Recording]:
    records: list[Recording] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if line.strip():
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise CorpusError(f"line {line_number}: invalid JSON: {error}") from error
            records.append(parse_record(raw, path.parent.resolve(), line_number))
    if not records:
        raise CorpusError("corpus manifest is empty")
    validate_partitions(records, required_splits)
    return sorted(records, key=lambda item: (item.split, item.language, item.recording_id))


def validate_partitions(
    records: Iterable[Recording], required_splits: frozenset[str] = frozenset(SPLITS)
) -> None:
    records = list(records)
    if not required_splits or not required_splits <= SPLITS:
        raise CorpusError("required_splits must be a non-empty subset of known splits")
    observed_splits = {record.split for record in records}
    if observed_splits != required_splits:
        raise CorpusError(
            f"expected exactly splits {sorted(required_splits)}, got {sorted(observed_splits)}"
        )
    ids = [record.recording_id for record in records]
    if len(ids) != len(set(ids)):
        raise CorpusError("recording_id values must be unique")

    group_split: dict[str, str] = {}
    speaker_split: dict[str, str] = {}
    languages_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    holdout_counts: dict[str, int] = {language: 0 for language in LANGUAGES}
    for record in records:
        languages_by_split[record.split].add(record.language)
        previous_group_split = group_split.setdefault(record.group_id, record.split)
        if previous_group_split != record.split:
            raise CorpusError(f"group {record.group_id} crosses data splits")
        for speaker_id in record.speaker_ids:
            global_id = f"{record.speaker_namespace}/{speaker_id}"
            previous_speaker_split = speaker_split.setdefault(global_id, record.split)
            if previous_speaker_split != record.split:
                raise CorpusError(f"speaker {global_id} crosses data splits")
        if record.split == "holdout":
            holdout_counts[record.language] += 1
            if abs(record.duration_seconds - 3600) > 0.01:
                raise CorpusError(
                    f"{record.recording_id}: holdout must be exactly 3600 seconds"
                )
            if len(record.speaker_ids) < 5:
                raise CorpusError(
                    f"{record.recording_id}: holdout has fewer than five speakers"
                )
    for split in required_splits:
        observed_languages = languages_by_split[split]
        if observed_languages != LANGUAGES:
            raise CorpusError(f"split {split} must contain both zh and en recordings")
    if "holdout" in required_splits:
        for language, count in holdout_counts.items():
            if count < MINIMUM_HOLDOUTS_PER_LANGUAGE:
                raise CorpusError(
                    f"language {language} needs at least {MINIMUM_HOLDOUTS_PER_LANGUAGE} holdouts"
                )


def recording_manifest_row(
    record: Recording, include_reference: bool
) -> dict[str, object]:
    row: dict[str, object] = {
        "recording_id": record.recording_id,
        "language": record.language,
        "audio_filepath": str(record.audio_path),
        "offset": 0,
        "duration": record.duration_seconds,
        "label": "infer",
        "text": "-",
    }
    if include_reference:
        row["num_speakers"] = len(record.speaker_ids)
        row["rttm_filepath"] = str(record.rttm_path)
    return row


def encode_jsonl(rows: Iterable[dict[str, object]]) -> bytes:
    return (
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    ).encode()


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def write_new_directory(output: Path, files: dict[str, bytes]) -> None:
    if output.exists():
        raise CorpusError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        for relative, content in files.items():
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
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


def prepare(corpus_path: Path, output: Path, scope: str) -> None:
    scopes = {
        "full": frozenset(SPLITS),
        "development-only": frozenset({"train", "development"}),
    }
    try:
        required_splits = scopes[scope]
    except KeyError as error:
        raise CorpusError(f"unknown preparation scope: {scope}") from error
    records = load_corpus(corpus_path.resolve(), required_splits)
    by_split = {split: [record for record in records if record.split == split] for split in SPLITS}
    files = {
        "train_manifest.jsonl": encode_jsonl(
            recording_manifest_row(item, True) for item in by_split["train"]
        ),
        "development_manifest.jsonl": encode_jsonl(
            recording_manifest_row(item, True) for item in by_split["development"]
        ),
        "development_inference_manifest.jsonl": encode_jsonl(
            recording_manifest_row(item, False) for item in by_split["development"]
        ),
        "development_reference_manifest.jsonl": encode_jsonl(
            recording_manifest_row(item, True) for item in by_split["development"]
        ),
    }
    if scope == "full":
        files["holdout_inference_manifest.jsonl"] = encode_jsonl(
            recording_manifest_row(item, False) for item in by_split["holdout"]
        )
        files["holdout_reference_manifest.jsonl"] = encode_jsonl(
            recording_manifest_row(item, True) for item in by_split["holdout"]
        )
    inventory = [
        {
            "recordingId": item.recording_id,
            "language": item.language,
            "split": item.split,
            "groupId": item.group_id,
            "durationSeconds": item.duration_seconds,
            "referenceSpeakerCount": len(item.speaker_ids),
            "audioSHA256": item.audio_sha256,
            "rttmSHA256": item.rttm_sha256,
        }
        for item in records
    ]
    freeze = {
        "schemaVersion": 1,
        "scope": scope,
        "includedSplits": sorted(required_splits),
        "sourceManifestSHA256": sha256(corpus_path.resolve()),
        "records": inventory,
        "generatedFilesSHA256": {
            name: hashlib.sha256(content).hexdigest() for name, content in sorted(files.items())
        },
        "inferenceManifestContainsReference": False,
    }
    files["freeze.json"] = canonical_json(freeze)
    write_new_directory(output.resolve(), files)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("full", "development-only"), required=True)
    arguments = parser.parse_args()
    try:
        prepare(arguments.corpus, arguments.output, arguments.scope)
    except CorpusError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
