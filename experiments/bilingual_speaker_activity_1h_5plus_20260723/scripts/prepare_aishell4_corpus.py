#!/usr/bin/env python3
"""Prepare the frozen AISHELL-4 custom development/training partition."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


ARCHIVE_REVISION = "711b0da412cc91f52ad7be1d07fe4e639ae0a659"
LICENSE = "CC BY-SA 4.0"
SAMPLE_RATE_HZ = 16000
ELIGIBLE_ROOM = re.compile(r"^(?P<group>.+_R00(?P<room>[134]))S\d+C\d+$")
ROOM_SPLITS = {"1": "development", "3": "train", "4": "train"}
SOURCE_PARTITIONS = {
    "train_L": frozenset({"1"}),
    "test": frozenset({"3", "4"}),
}
TRANSCODE_WORKERS = 4


class PreparationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Turn:
    start: float
    duration: float
    speaker: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rttm(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            raise PreparationError(f"{path}:{line_number}: invalid RTTM")
        try:
            start = float(fields[3])
            duration = float(fields[4])
        except ValueError as error:
            raise PreparationError(f"{path}:{line_number}: invalid RTTM time") from error
        if (
            not math.isfinite(start)
            or not math.isfinite(duration)
            or start < 0
            or duration <= 0
            or not fields[7]
        ):
            raise PreparationError(f"{path}:{line_number}: invalid RTTM turn")
        turns.append(Turn(start, duration, fields[7]))
    if not turns:
        raise PreparationError(f"{path}: empty RTTM")
    speaker_count = len({turn.speaker for turn in turns})
    if speaker_count < 4 or speaker_count > 10:
        raise PreparationError(f"{path}: expected 4--10 speakers, found {speaker_count}")
    return turns


def probe_audio(path: Path) -> tuple[int, int, float]:
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels,duration",
            "-of", "json", str(path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise PreparationError(f"{path}: expected exactly one audio stream")
    stream = streams[0]
    return int(stream["sample_rate"]), int(stream["channels"]), float(stream["duration"])


def transcode_channel_zero(source: Path, destination: Path) -> float:
    sample_rate, channels, duration = probe_audio(source)
    if sample_rate != SAMPLE_RATE_HZ or channels != 8 or duration < 16.0:
        raise PreparationError(
            f"{source}: expected 16 kHz, eight-channel, >=16 s audio; "
            f"got {sample_rate} Hz, {channels} channels, {duration:.3f} s"
        )
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
            "-map", "0:a:0", "-af", "pan=mono|c0=c0", "-ar", str(SAMPLE_RATE_HZ),
            "-ac", "1", "-c:a", "pcm_s16le", "-fflags", "+bitexact",
            "-flags:a", "+bitexact", "-map_metadata", "-1", str(destination),
        ],
        check=True,
    )
    with wave.open(str(destination), "rb") as audio:
        properties = (
            audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
            audio.getcomptype(),
        )
        output_duration = audio.getnframes() / audio.getframerate()
    if properties != (1, 2, SAMPLE_RATE_HZ, "NONE"):
        raise PreparationError(f"{destination}: invalid prepared WAV {properties}")
    if abs(output_duration - duration) > 0.02:
        raise PreparationError(f"{source}: prepared duration changed")
    return output_duration


def canonical_recording_id(source_stem: str) -> str:
    return "aishell4-" + re.sub(r"[^a-z0-9]+", "-", source_stem.lower()).strip("-")


def prepare(snapshot_root: Path, output: Path, revision: str) -> dict[str, object]:
    if revision != ARCHIVE_REVISION:
        raise PreparationError(
            f"AISHELL-4 source must use frozen revision {ARCHIVE_REVISION}"
        )
    snapshot_root = snapshot_root.resolve()
    if output.exists():
        raise PreparationError(f"output already exists: {output}")
    sources: list[tuple[Path, Path, re.Match[str], str]] = []
    for source_partition, allowed_rooms in SOURCE_PARTITIONS.items():
        wav_directory = snapshot_root / source_partition / "wav"
        rttm_directory = snapshot_root / source_partition / "TextGrid"
        if not wav_directory.is_dir() or not rttm_directory.is_dir():
            raise PreparationError(
                f"snapshot must contain {source_partition}/wav and TextGrid"
            )
        partition_count = 0
        for audio in sorted(wav_directory.glob("*.flac")):
            match = ELIGIBLE_ROOM.fullmatch(audio.stem)
            if match is None or match.group("room") not in allowed_rooms:
                continue
            rttm = rttm_directory / f"{audio.stem}.rttm"
            if not rttm.is_file():
                raise PreparationError(f"missing paired RTTM: {rttm}")
            sources.append((audio, rttm, match, source_partition))
            partition_count += 1
        if partition_count == 0:
            raise PreparationError(
                f"snapshot contains no eligible {source_partition} sessions"
            )
    if not sources:
        raise PreparationError("snapshot contains no eligible AISHELL-4 sessions")
    if any("R002" in audio.stem for audio, _, _, _ in sources):
        raise PreparationError("R002 holdout must never enter development or training")
    observed_rooms = {match.group("room") for _, _, match, _ in sources}
    if observed_rooms != set(ROOM_SPLITS):
        raise PreparationError("snapshot must contain R001, R003, and R004")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        (temporary / "audio").mkdir()
        (temporary / "rttm").mkdir()

        def prepare_source(
            source: tuple[Path, Path, re.Match[str], str],
        ) -> tuple[dict[str, object], dict[str, object]]:
            source_audio, source_rttm, match, source_partition = source
            turns = read_rttm(source_rttm)
            recording_id = canonical_recording_id(source_audio.stem)
            destination_audio = temporary / "audio" / f"{recording_id}.wav"
            destination_rttm = temporary / "rttm" / f"{recording_id}.rttm"
            duration = transcode_channel_zero(source_audio, destination_audio)
            if max(turn.start + turn.duration for turn in turns) > duration + 0.02:
                raise PreparationError(f"{source_rttm}: RTTM extends beyond audio")
            destination_rttm.write_text(
                "".join(
                    f"SPEAKER {recording_id} 1 {turn.start:.4f} {turn.duration:.4f} "
                    f"<NA> <NA> {turn.speaker} <NA> <NA>\n"
                    for turn in turns
                )
            )
            group = match.group("group").lower().replace("_", "-")
            split = ROOM_SPLITS[match.group("room")]
            return (
                {
                    "recording_id": recording_id,
                    "language": "zh",
                    "split": split,
                    "group_id": f"aishell4-{group}",
                    "speaker_namespace": f"aishell4-{group}",
                    "audio_path": str(
                        (output / "audio" / destination_audio.name).resolve()
                    ),
                    "rttm_path": str(
                        (output / "rttm" / destination_rttm.name).resolve()
                    ),
                },
                {
                    "recordingId": recording_id,
                    "sourceStem": source_audio.stem,
                    "sourcePartition": source_partition,
                    "roomGroup": match.group("group"),
                    "split": split,
                    "sourceAudioSHA256": sha256(source_audio),
                    "sourceRTTMSHA256": sha256(source_rttm),
                    "preparedAudioSHA256": sha256(destination_audio),
                    "preparedRTTMSHA256": sha256(destination_rttm),
                    "durationSeconds": duration,
                    "speakerCount": len({turn.speaker for turn in turns}),
                    "channelIndex": 0,
                },
            )

        rows: list[dict[str, object]] = []
        records: list[dict[str, object]] = []
        with ThreadPoolExecutor(
            max_workers=TRANSCODE_WORKERS,
            thread_name_prefix="aishell4-prepare",
        ) as executor:
            for row, record in executor.map(prepare_source, sources):
                rows.append(row)
                records.append(record)
        rows_bytes = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        ).encode()
        (temporary / "corpus_rows.jsonl").write_bytes(rows_bytes)
        freeze = {
            "schemaVersion": 1,
            "dataset": "AISHELL-4 frozen train_L/test subset",
            "source": "https://www.openslr.org/111/",
            "mirror": "https://huggingface.co/datasets/AISHELL/AISHELL-4",
            "datasetRevision": revision,
            "license": LICENSE,
            "developmentRooms": ["R001"],
            "trainingRooms": ["R003", "R004"],
            "excludedRooms": ["R002"],
            "partitionUse": {
                "train_L/R001": "development",
                "test/R003,R004": "training",
            },
            "fixedChannelIndex": 0,
            "transcodeWorkers": TRANSCODE_WORKERS,
            "records": records,
            "corpusRowsSHA256": hashlib.sha256(rows_bytes).hexdigest(),
        }
        (temporary / "freeze.json").write_text(
            json.dumps(freeze, indent=2, sort_keys=True) + "\n"
        )
        os.rename(temporary, output)
        return freeze
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = prepare(
        arguments.snapshot_root, arguments.output.resolve(), arguments.dataset_revision
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (
        PreparationError,
        OSError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
        wave.Error,
    ) as error:
        raise SystemExit(str(error)) from error
