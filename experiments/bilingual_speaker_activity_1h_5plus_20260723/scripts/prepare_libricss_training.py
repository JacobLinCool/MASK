#!/usr/bin/env python3
"""Prepare all LibriCSS mini-sessions as English SDM training recordings."""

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


class PreparationError(ValueError):
    pass


@dataclass(frozen=True)
class Turn:
    speaker_id: str
    start: float
    end: float


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_meeting_info(path: Path) -> list[Turn]:
    lines = path.read_text().splitlines()
    if not lines or lines[0].split("\t")[:4] != [
        "start_time",
        "end_time",
        "speaker",
        "utterance_id",
    ]:
        raise PreparationError(f"{path}: unexpected meeting_info header")
    turns: list[Turn] = []
    for line_number, line in enumerate(lines[1:], start=2):
        fields = line.split("\t", maxsplit=4)
        if len(fields) != 5:
            raise PreparationError(f"{path}:{line_number}: invalid meeting_info row")
        try:
            start = float(fields[0])
            end = float(fields[1])
        except ValueError as error:
            raise PreparationError(f"{path}:{line_number}: invalid time") from error
        speaker = fields[2].strip()
        if (
            not speaker
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            raise PreparationError(f"{path}:{line_number}: invalid speaker turn")
        turns.append(Turn(speaker, start, end))
    if not turns:
        raise PreparationError(f"{path}: no speaker turns")
    return sorted(turns, key=lambda item: (item.start, item.end, item.speaker_id))


def transcode_channel_zero(source: Path, destination: Path) -> float:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-af",
            "pan=mono|c0=c0",
            "-ar",
            "16000",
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
            )
            duration = audio.getnframes() / audio.getframerate()
    except (wave.Error, EOFError) as error:
        raise PreparationError(f"{destination}: invalid WAV") from error
    if properties != (1, 2, 16000, "NONE"):
        raise PreparationError(f"{destination}: output is not mono 16 kHz PCM16")
    return duration


def write_rttm(path: Path, recording_id: str, turns: list[Turn], duration: float) -> None:
    if max(turn.end for turn in turns) > duration + 0.01:
        raise PreparationError(f"{recording_id}: annotations exceed the waveform")
    rows = [
        f"SPEAKER {recording_id} 1 {turn.start:.6f} {turn.end - turn.start:.6f} "
        f"<NA> <NA> {turn.speaker_id} <NA> <NA>"
        for turn in turns
    ]
    path.write_text("\n".join(rows) + "\n")


def prepare(config_path: Path, archive: Path, corpus_root: Path, output: Path) -> None:
    config_path = config_path.resolve()
    archive = archive.resolve()
    corpus_root = corpus_root.resolve()
    config = json.loads(config_path.read_text())
    if config.get("schemaVersion") != 1:
        raise PreparationError("unsupported LibriCSS config schema")
    if not archive.is_file():
        raise PreparationError(f"source archive does not exist: {archive}")
    if archive.stat().st_size != int(config["sourceArchiveBytes"]):
        raise PreparationError("LibriCSS source archive size changed")
    if sha256(archive) != config["sourceArchiveSHA256"]:
        raise PreparationError("LibriCSS source archive SHA-256 changed")
    if output.exists():
        raise PreparationError(f"output already exists: {output}")

    conditions = config["conditions"]
    expected_sessions = int(config["sessionsPerCondition"])
    expected_speakers = int(config["speakersPerMiniSession"])
    sessions: list[tuple[str, Path, Path, list[Turn]]] = []
    for condition in conditions:
        condition_root = corpus_root / condition
        condition_sessions = sorted(path for path in condition_root.iterdir() if path.is_dir())
        if len(condition_sessions) != expected_sessions:
            raise PreparationError(
                f"{condition}: expected {expected_sessions} sessions, got {len(condition_sessions)}"
            )
        for session in condition_sessions:
            source_audio = session / "record" / "raw_recording.wav"
            meeting_info = session / "transcription" / "meeting_info.txt"
            if not source_audio.is_file() or not meeting_info.is_file():
                raise PreparationError(f"{session}: missing audio or transcription")
            turns = read_meeting_info(meeting_info)
            if len({turn.speaker_id for turn in turns}) != expected_speakers:
                raise PreparationError(f"{session}: expected exactly eight speakers")
            recording_id = f"libricss-{condition}-{session.name}"
            sessions.append((recording_id, source_audio, meeting_info, turns))

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        corpus_rows: list[dict[str, str]] = []
        inventory: list[dict[str, object]] = []
        for recording_id, source_audio, meeting_info, turns in sessions:
            wav_path = temporary / "audio" / f"{recording_id}.wav"
            rttm_path = temporary / "rttm" / f"{recording_id}.rttm"
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            rttm_path.parent.mkdir(parents=True, exist_ok=True)
            duration = transcode_channel_zero(source_audio, wav_path)
            write_rttm(rttm_path, recording_id, turns, duration)
            corpus_rows.append(
                {
                    "recording_id": recording_id,
                    "language": "en",
                    "split": "train",
                    "group_id": recording_id,
                    "speaker_namespace": "libricss-global",
                    "audio_path": str((output / wav_path.relative_to(temporary)).resolve()),
                    "rttm_path": str((output / rttm_path.relative_to(temporary)).resolve()),
                }
            )
            inventory.append(
                {
                    "recordingId": recording_id,
                    "durationSeconds": duration,
                    "sourceAudioPath": str(source_audio),
                    "meetingInfoSHA256": sha256(meeting_info),
                    "speakerIds": sorted({turn.speaker_id for turn in turns}),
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
            "corpus": config["corpus"],
            "configSHA256": sha256(config_path),
            "sourceArchiveSHA256": config["sourceArchiveSHA256"],
            "recordingCount": len(inventory),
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
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        prepare(
            arguments.config,
            arguments.archive,
            arguments.corpus_root,
            arguments.output.resolve(),
        )
    except (PreparationError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
