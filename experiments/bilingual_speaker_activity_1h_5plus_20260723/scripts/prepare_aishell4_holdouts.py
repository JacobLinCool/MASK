#!/usr/bin/env python3
"""Build three frozen, one-hour Mandarin holdouts without exposing them to inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REQUIRED_DURATION_SECONDS = 3600.0
REQUIRED_SAMPLE_RATE_HZ = 16000
MINIMUM_SPEAKERS = 5


class PreparationError(ValueError):
    pass


@dataclass(frozen=True)
class Turn:
    speaker_id: str
    start: float
    end: float


@dataclass(frozen=True)
class Source:
    recording_id: str
    annotated_end_seconds: float
    audio_sha256: str
    rttm_sha256: str
    audio_path: Path
    rttm_path: Path


@dataclass(frozen=True)
class Holdout:
    recording_id: str
    speaker_ids: tuple[str, ...]
    sources: tuple[Source, ...]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sha(path: Path, expected: object, label: str) -> None:
    if not path.is_file():
        raise PreparationError(f"{label} does not exist: {path}")
    if not isinstance(expected, str) or len(expected) != 64:
        raise PreparationError(f"{label} has no valid frozen SHA-256")
    actual = sha256(path)
    if actual != expected:
        raise PreparationError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")


def read_rttm(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        fields = raw_line.split()
        if not fields:
            continue
        if len(fields) < 8 or fields[0] != "SPEAKER":
            raise PreparationError(f"{path}:{line_number}: invalid RTTM")
        try:
            start = float(fields[3])
            duration = float(fields[4])
        except ValueError as error:
            raise PreparationError(f"{path}:{line_number}: invalid RTTM time") from error
        end = start + duration
        if (
            not fields[7]
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            raise PreparationError(f"{path}:{line_number}: invalid RTTM turn")
        turns.append(Turn(fields[7], start, end))
    if not turns:
        raise PreparationError(f"{path}: empty RTTM")
    return turns


def load_selection(path: Path, source_directory: Path) -> tuple[dict[str, object], list[Holdout]]:
    raw = json.loads(path.read_text())
    if raw.get("schemaVersion") != 1:
        raise PreparationError("unsupported selection schema")
    if raw.get("frozenBeforeAudioDownloadOrModelInference") is not True:
        raise PreparationError("holdout was not frozen before audio access and inference")
    if float(raw.get("durationSeconds", 0)) != REQUIRED_DURATION_SECONDS:
        raise PreparationError("holdout duration must be exactly 3600 seconds")
    if int(raw.get("sampleRateHz", 0)) != REQUIRED_SAMPLE_RATE_HZ:
        raise PreparationError("holdout sample rate must be exactly 16 kHz")
    if int(raw.get("channelIndex", -1)) != 0:
        raise PreparationError("only frozen channel 0 is eligible")

    holdouts: list[Holdout] = []
    seen_recordings: set[str] = set()
    for item in raw.get("holdouts", []):
        if not isinstance(item, dict):
            raise PreparationError("holdout entry is not an object")
        recording_id = item.get("recordingId")
        speaker_ids = item.get("speakerIds")
        if not isinstance(recording_id, str) or not recording_id:
            raise PreparationError("holdout recordingId is missing")
        if recording_id in seen_recordings:
            raise PreparationError(f"duplicate holdout recordingId: {recording_id}")
        seen_recordings.add(recording_id)
        if not isinstance(speaker_ids, list) or any(not isinstance(x, str) for x in speaker_ids):
            raise PreparationError(f"{recording_id}: invalid speakerIds")
        canonical_speakers = tuple(sorted(set(speaker_ids)))
        if len(canonical_speakers) < MINIMUM_SPEAKERS:
            raise PreparationError(f"{recording_id}: fewer than five frozen speakers")
        sources: list[Source] = []
        for source_item in item.get("sources", []):
            source_id = source_item.get("recordingId")
            if not isinstance(source_id, str) or not source_id:
                raise PreparationError(f"{recording_id}: source recordingId is missing")
            source = Source(
                recording_id=source_id,
                annotated_end_seconds=float(source_item.get("annotatedEndSeconds", 0)),
                audio_sha256=str(source_item.get("audioSHA256", "")),
                rttm_sha256=str(source_item.get("rttmSHA256", "")),
                audio_path=(source_directory / f"{source_id}.flac").resolve(),
                rttm_path=(source_directory / f"{source_id}.rttm").resolve(),
            )
            if not math.isfinite(source.annotated_end_seconds) or source.annotated_end_seconds <= 0:
                raise PreparationError(f"{source_id}: invalid frozen annotated endpoint")
            require_sha(source.audio_path, source.audio_sha256, f"{source_id} audio")
            require_sha(source.rttm_path, source.rttm_sha256, f"{source_id} RTTM")
            turns = read_rttm(source.rttm_path)
            endpoint = max(turn.end for turn in turns)
            observed_speakers = tuple(sorted({turn.speaker_id for turn in turns}))
            if abs(endpoint - source.annotated_end_seconds) > 0.0001:
                raise PreparationError(f"{source_id}: annotated endpoint changed")
            if observed_speakers != canonical_speakers:
                raise PreparationError(f"{source_id}: speaker set changed")
            sources.append(source)
        if len(sources) < 2:
            raise PreparationError(f"{recording_id}: fewer than two consecutive sources")
        if sum(source.annotated_end_seconds for source in sources) < REQUIRED_DURATION_SECONDS:
            raise PreparationError(f"{recording_id}: source annotations do not cover one hour")
        holdouts.append(Holdout(recording_id, canonical_speakers, tuple(sources)))
    if len(holdouts) < 3:
        raise PreparationError("selection needs at least three Mandarin holdouts")
    return raw, holdouts


def transcode_composite(holdout: Holdout, destination: Path) -> None:
    command = ["ffmpeg", "-nostdin", "-v", "error"]
    for source in holdout.sources:
        command.extend(["-i", str(source.audio_path)])
    filters: list[str] = []
    labels: list[str] = []
    for index, source in enumerate(holdout.sources):
        label = f"a{index}"
        labels.append(f"[{label}]")
        filters.append(
            f"[{index}:a]pan=mono|c0=c0,atrim=duration={source.annotated_end_seconds:.4f},"
            f"asetpts=PTS-STARTPTS[{label}]"
        )
    filters.append(
        "".join(labels)
        + f"concat=n={len(labels)}:v=0:a=1,atrim=duration={REQUIRED_DURATION_SECONDS:.1f}[out]"
    )
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-ar",
            str(REQUIRED_SAMPLE_RATE_HZ),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-map_metadata",
            "-1",
            str(destination),
        ]
    )
    subprocess.run(command, check=True)
    try:
        with wave.open(str(destination), "rb") as audio:
            properties = (
                audio.getnchannels(),
                audio.getsampwidth(),
                audio.getframerate(),
                audio.getcomptype(),
                audio.getnframes(),
            )
    except (wave.Error, EOFError) as error:
        raise PreparationError(f"{destination}: invalid composite WAV") from error
    expected_frames = int(REQUIRED_DURATION_SECONDS * REQUIRED_SAMPLE_RATE_HZ)
    if properties != (1, 2, REQUIRED_SAMPLE_RATE_HZ, "NONE", expected_frames):
        raise PreparationError(f"{holdout.recording_id}: composite is not exactly one hour")


def composite_turns(holdout: Holdout) -> list[Turn]:
    output: list[Turn] = []
    offset = 0.0
    for source in holdout.sources:
        for turn in read_rttm(source.rttm_path):
            start = offset + turn.start
            end = min(offset + turn.end, REQUIRED_DURATION_SECONDS)
            if start < end:
                output.append(Turn(turn.speaker_id, start, end))
        offset += source.annotated_end_seconds
    return sorted(output, key=lambda item: (item.start, item.end, item.speaker_id))


def write_rttm(path: Path, recording_id: str, turns: Iterable[Turn]) -> None:
    rows = [
        f"SPEAKER {recording_id} 1 {turn.start:.4f} {turn.end - turn.start:.4f} "
        f"<NA> <NA> {turn.speaker_id} <NA> <NA>"
        for turn in turns
    ]
    path.write_text("\n".join(rows) + "\n")


def prepare(selection_path: Path, source_directory: Path, output: Path) -> None:
    selection_path = selection_path.resolve()
    source_directory = source_directory.resolve()
    if output.exists():
        raise PreparationError(f"output already exists: {output}")
    selection, holdouts = load_selection(selection_path, source_directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        corpus_rows: list[dict[str, str]] = []
        inventory: list[dict[str, object]] = []
        for holdout in holdouts:
            wav_path = temporary / "audio" / f"{holdout.recording_id}.wav"
            rttm_path = temporary / "rttm" / f"{holdout.recording_id}.rttm"
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            rttm_path.parent.mkdir(parents=True, exist_ok=True)
            transcode_composite(holdout, wav_path)
            write_rttm(rttm_path, holdout.recording_id, composite_turns(holdout))
            corpus_rows.append(
                {
                    "recording_id": holdout.recording_id,
                    "language": "zh",
                    "split": "holdout",
                    "group_id": "aishell4-r002-holdout",
                    "speaker_namespace": "aishell4-r002-global",
                    "audio_path": str((output / wav_path.relative_to(temporary)).resolve()),
                    "rttm_path": str((output / rttm_path.relative_to(temporary)).resolve()),
                }
            )
            inventory.append(
                {
                    "recordingId": holdout.recording_id,
                    "sourceRecordingIds": [source.recording_id for source in holdout.sources],
                    "durationSeconds": REQUIRED_DURATION_SECONDS,
                    "speakerIds": list(holdout.speaker_ids),
                    "audioSHA256": sha256(wav_path),
                    "rttmSHA256": sha256(rttm_path),
                }
            )
        rows_text = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in corpus_rows
        )
        (temporary / "corpus_rows.jsonl").write_text(rows_text)
        freeze = {
            "schemaVersion": 1,
            "dataset": selection["dataset"],
            "datasetRevision": selection["datasetRevision"],
            "selectionSHA256": sha256(selection_path),
            "records": inventory,
            "corpusRowsSHA256": hashlib.sha256(rows_text.encode()).hexdigest(),
            "referenceAvailableAtInference": False,
        }
        (temporary / "freeze.json").write_text(
            json.dumps(freeze, indent=2, sort_keys=True) + "\n"
        )
        os.rename(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--source-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        prepare(arguments.selection, arguments.source_directory, arguments.output.resolve())
    except (PreparationError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
