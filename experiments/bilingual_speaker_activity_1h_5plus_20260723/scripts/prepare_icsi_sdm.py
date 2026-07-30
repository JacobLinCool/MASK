#!/usr/bin/env python3
"""Freeze continuous one-hour ICSI single-distant-microphone evaluation assets."""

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
import xml.etree.ElementTree as ET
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
class SelectionRecord:
    meeting_id: str
    split: str
    audio_path: Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_selection(path: Path) -> tuple[dict[str, object], list[SelectionRecord]]:
    raw = json.loads(path.read_text())
    if raw.get("schemaVersion") != 1:
        raise PreparationError("unsupported selection schema")
    if float(raw.get("durationSeconds", 0)) != REQUIRED_DURATION_SECONDS:
        raise PreparationError("selection duration must be exactly 3600 seconds")
    if int(raw.get("sampleRateHz", 0)) != REQUIRED_SAMPLE_RATE_HZ:
        raise PreparationError("selection sample rate must be exactly 16 kHz")
    if raw.get("microphone") != "single distant microphone channel 6":
        raise PreparationError("only the frozen ICSI channel 6 SDM condition is eligible")

    records: list[SelectionRecord] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(raw.get("records", []), start=1):
        if not isinstance(item, dict):
            raise PreparationError(f"record {index} is not an object")
        meeting_id = item.get("meetingId")
        split = item.get("split")
        audio_value = item.get("audioPath")
        if not isinstance(meeting_id, str) or not meeting_id:
            raise PreparationError(f"record {index} has no meetingId")
        if meeting_id in seen_ids:
            raise PreparationError(f"duplicate meetingId: {meeting_id}")
        seen_ids.add(meeting_id)
        if split not in {"development", "holdout"}:
            raise PreparationError(f"{meeting_id}: split must be development or holdout")
        if not isinstance(audio_value, str) or not audio_value:
            raise PreparationError(f"{meeting_id}: audioPath is missing")
        audio_path = Path(audio_value)
        if not audio_path.is_absolute():
            audio_path = path.parent / audio_path
        audio_path = audio_path.resolve()
        if not audio_path.is_file():
            raise PreparationError(f"{meeting_id}: source audio does not exist: {audio_path}")
        records.append(SelectionRecord(meeting_id, split, audio_path))

    if sum(record.split == "holdout" for record in records) < 3:
        raise PreparationError("selection needs at least three English holdouts")
    if not any(record.split == "development" for record in records):
        raise PreparationError("selection needs an English development meeting")
    return raw, records


def parse_turns(segments_directory: Path, meeting_id: str) -> list[Turn]:
    paths = sorted(segments_directory.glob(f"{meeting_id}.*.segs.xml"))
    if not paths:
        raise PreparationError(f"{meeting_id}: no NXT segment annotations")
    turns: list[Turn] = []
    for path in paths:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as error:
            raise PreparationError(f"{path}: invalid XML: {error}") from error
        for element in root:
            if element.tag != "segment":
                continue
            speaker = element.attrib.get("participant", "").strip()
            try:
                start = float(element.attrib["starttime"])
                end = float(element.attrib["endtime"])
            except (KeyError, ValueError) as error:
                raise PreparationError(f"{path}: invalid segment time") from error
            if (
                not speaker
                or not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end <= start
            ):
                raise PreparationError(f"{path}: invalid speaker turn")
            clipped_end = min(end, REQUIRED_DURATION_SECONDS)
            if start < clipped_end:
                turns.append(Turn(speaker, start, clipped_end))
    if not turns:
        raise PreparationError(f"{meeting_id}: no turns in the first hour")
    return merge_same_speaker_overlaps(turns)


def merge_same_speaker_overlaps(turns: Iterable[Turn]) -> list[Turn]:
    by_speaker: dict[str, list[Turn]] = {}
    for turn in turns:
        by_speaker.setdefault(turn.speaker_id, []).append(turn)
    merged: list[Turn] = []
    for speaker, speaker_turns in sorted(by_speaker.items()):
        for turn in sorted(speaker_turns, key=lambda item: (item.start, item.end)):
            if merged and merged[-1].speaker_id == speaker and turn.start <= merged[-1].end:
                previous = merged[-1]
                merged[-1] = Turn(speaker, previous.start, max(previous.end, turn.end))
            else:
                merged.append(turn)
    return sorted(merged, key=lambda item: (item.start, item.end, item.speaker_id))


def validate_partitions(records: Iterable[SelectionRecord], turns: dict[str, list[Turn]]) -> None:
    speakers_by_split: dict[str, set[str]] = {"development": set(), "holdout": set()}
    for record in records:
        meeting_speakers = {turn.speaker_id for turn in turns[record.meeting_id]}
        if len(meeting_speakers) < MINIMUM_SPEAKERS:
            raise PreparationError(
                f"{record.meeting_id}: fewer than {MINIMUM_SPEAKERS} speakers in first hour"
            )
        speakers_by_split[record.split].update(meeting_speakers)
    overlap = speakers_by_split["development"] & speakers_by_split["holdout"]
    if overlap:
        raise PreparationError(
            "development and holdout share global ICSI speakers: " + ", ".join(sorted(overlap))
        )


def transcode_first_hour(source: Path, destination: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-t",
            "3600.0",
            "-ac",
            "1",
            "-ar",
            str(REQUIRED_SAMPLE_RATE_HZ),
            "-c:a",
            "pcm_s16le",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-map_metadata",
            "-1",
            str(destination),
        ],
        check=True,
    )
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
        raise PreparationError(f"{destination}: invalid transcoded WAV") from error
    expected_frames = int(REQUIRED_DURATION_SECONDS * REQUIRED_SAMPLE_RATE_HZ)
    if properties != (1, 2, REQUIRED_SAMPLE_RATE_HZ, "NONE", expected_frames):
        raise PreparationError(
            f"{source}: source is shorter than one hour or transcoding was not exact: {properties}"
        )


def write_rttm(path: Path, meeting_id: str, turns: Iterable[Turn]) -> None:
    rows = [
        f"SPEAKER {meeting_id} 1 {turn.start:.4f} {turn.end - turn.start:.4f} "
        f"<NA> <NA> {turn.speaker_id} <NA> <NA>"
        for turn in turns
    ]
    path.write_text("\n".join(rows) + "\n")


def prepare(selection_path: Path, nxt_root: Path, output: Path) -> None:
    selection_path = selection_path.resolve()
    nxt_root = nxt_root.resolve()
    segments_directory = nxt_root / "Segments"
    if not segments_directory.is_dir():
        raise PreparationError(f"NXT Segments directory does not exist: {segments_directory}")
    if output.exists():
        raise PreparationError(f"output already exists: {output}")
    selection, records = load_selection(selection_path)
    turns = {record.meeting_id: parse_turns(segments_directory, record.meeting_id) for record in records}
    validate_partitions(records, turns)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        corpus_rows: list[dict[str, str]] = []
        inventory: list[dict[str, object]] = []
        for record in records:
            wav_path = temporary / "audio" / f"{record.meeting_id}_first_hour_sdm6.wav"
            rttm_path = temporary / "rttm" / f"{record.meeting_id}_first_hour.rttm"
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            rttm_path.parent.mkdir(parents=True, exist_ok=True)
            transcode_first_hour(record.audio_path, wav_path)
            write_rttm(rttm_path, record.meeting_id, turns[record.meeting_id])
            corpus_rows.append(
                {
                    "recording_id": f"icsi-{record.meeting_id}-sdm6-first-hour",
                    "language": "en",
                    "split": record.split,
                    "group_id": f"icsi-meeting-{record.meeting_id}",
                    "speaker_namespace": "icsi-global",
                    "audio_path": str((output / wav_path.relative_to(temporary)).resolve()),
                    "rttm_path": str((output / rttm_path.relative_to(temporary)).resolve()),
                }
            )
            inventory.append(
                {
                    "meetingId": record.meeting_id,
                    "split": record.split,
                    "sourceAudioPath": str(record.audio_path),
                    "sourceAudioSHA256": sha256(record.audio_path),
                    "audioSHA256": sha256(wav_path),
                    "rttmSHA256": sha256(rttm_path),
                    "durationSeconds": REQUIRED_DURATION_SECONDS,
                    "speakerIds": sorted({turn.speaker_id for turn in turns[record.meeting_id]}),
                    "turnCount": len(turns[record.meeting_id]),
                }
            )

        rows_text = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in corpus_rows
        )
        (temporary / "corpus_rows.jsonl").write_text(rows_text)
        freeze = {
            "schemaVersion": 1,
            "corpus": selection["corpus"],
            "license": selection["license"],
            "microphone": selection["microphone"],
            "selectionSHA256": sha256(selection_path),
            "nxtMetadataSHA256": sha256(nxt_root / "ICSI-metadata.xml"),
            "records": inventory,
            "corpusRowsSHA256": hashlib.sha256(rows_text.encode()).hexdigest(),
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
    parser.add_argument("--nxt-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        prepare(arguments.selection, arguments.nxt_root, arguments.output.resolve())
    except (PreparationError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
