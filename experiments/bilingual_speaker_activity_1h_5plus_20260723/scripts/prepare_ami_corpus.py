#!/usr/bin/env python3
"""Prepare the frozen AMI scenario train/development corpus from only-words RTTM."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import download_ami_snapshot


SAMPLE_RATE_HZ = 16000
EXPECTED_MEETING_COUNT = 116
EXPECTED_TRAINING_MEETING_COUNT = 96
EXPECTED_DEVELOPMENT_MEETING_COUNT = 20
PARTICIPANT_ID = re.compile(r"^[MF][IET][EDO][0-9]{3}(?:[A-Z]{2,3})?$")
NORMALIZE_WORKERS = 4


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


def normalize_audio(source: Path, destination: Path) -> dict[str, object]:
    try:
        with wave.open(str(source), "rb") as handle:
            properties = (
                handle.getnchannels(),
                handle.getsampwidth(),
                handle.getframerate(),
                handle.getcomptype(),
            )
            frame_count = handle.getnframes()
            if (
                properties[0] not in {1, 2}
                or properties[1:] != (2, SAMPLE_RATE_HZ, "NONE")
                or frame_count <= 0
            ):
                raise PreparationError(
                    f"{source}: expected 1--2 channel 16 kHz PCM16 WAV, got {properties}"
                )
            with wave.open(str(destination), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(SAMPLE_RATE_HZ)
                while frames := handle.readframes(1024 * 1024):
                    samples = array.array("h")
                    samples.frombytes(frames)
                    if sys.byteorder == "big":
                        samples.byteswap()
                    if properties[0] == 2:
                        samples = samples[0::2]
                    if sys.byteorder == "big":
                        samples.byteswap()
                    output.writeframesraw(samples.tobytes())
    except (wave.Error, EOFError) as error:
        raise PreparationError(f"{source}: invalid WAV: {error}") from error
    with wave.open(str(destination), "rb") as prepared:
        output_properties = (
            prepared.getnchannels(),
            prepared.getsampwidth(),
            prepared.getframerate(),
            prepared.getcomptype(),
            prepared.getnframes(),
        )
    if output_properties != (1, 2, SAMPLE_RATE_HZ, "NONE", frame_count):
        raise PreparationError(
            f"{destination}: normalized WAV violates canonical audio contract"
        )
    return {
        "sourceChannelCount": properties[0],
        "preparedChannelCount": 1,
        "frameCount": frame_count,
        "durationSeconds": frame_count / SAMPLE_RATE_HZ,
    }


def parse_rttm(content: bytes, meeting: str, audio_duration: float) -> list[Turn]:
    try:
        lines = content.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise PreparationError(f"{meeting}: RTTM is not UTF-8") from error
    turns: list[Turn] = []
    previous_start = -math.inf
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 10 or fields[0] != "SPEAKER" or fields[1] != meeting:
            raise PreparationError(f"{meeting}:{line_number}: invalid RTTM row")
        try:
            start = float(fields[3])
            duration = float(fields[4])
        except ValueError as error:
            raise PreparationError(
                f"{meeting}:{line_number}: invalid RTTM time"
            ) from error
        speaker = fields[7]
        end = start + duration
        if (
            fields[2] != "1"
            or not math.isfinite(start)
            or not math.isfinite(duration)
            or start < 0
            or duration <= 0
            or start < previous_start
            or end > audio_duration + 0.02
            or PARTICIPANT_ID.fullmatch(speaker) is None
        ):
            raise PreparationError(f"{meeting}:{line_number}: invalid RTTM turn")
        turns.append(Turn(start, duration, speaker))
        previous_start = start
    if not turns:
        raise PreparationError(f"{meeting}: RTTM contains no speech")
    speaker_count = len({turn.speaker for turn in turns})
    if speaker_count < 2 or speaker_count > 4:
        raise PreparationError(
            f"{meeting}: expected 2--4 scenario speakers, found {speaker_count}"
        )
    return turns


def encode_rttm(meeting: str, turns: list[Turn]) -> bytes:
    return "".join(
        f"SPEAKER {meeting} 1 {turn.start:.4f} {turn.duration:.4f} "
        f"<NA> <NA> {turn.speaker} <NA> <NA>\n"
        for turn in turns
    ).encode()


def load_json(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise PreparationError(f"{label} is unreadable: {path}") from error
    if not isinstance(value, dict):
        raise PreparationError(f"{label} must be a JSON object")
    return value


def resolve_snapshot_file(snapshot: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise PreparationError(f"{label} path is missing")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise PreparationError(f"{label} path must be snapshot-relative")
    path = (snapshot / relative).resolve()
    try:
        path.relative_to(snapshot)
    except ValueError as error:
        raise PreparationError(f"{label} escapes the snapshot") from error
    if not path.is_file():
        raise PreparationError(f"{label} does not exist: {path}")
    return path


def prepare(
    snapshot_root: Path,
    selection_path: Path,
    output: Path,
) -> dict[str, object]:
    snapshot = snapshot_root.resolve()
    selection_path = selection_path.resolve()
    output = output.resolve()
    if output.exists():
        raise PreparationError(f"output already exists: {output}")
    if sha256(selection_path) != download_ami_snapshot.FROZEN_SELECTION_SHA256:
        raise PreparationError("AMI selection does not match the frozen SHA-256")
    selection = load_json(selection_path, "selection")
    split_by_meeting = download_ami_snapshot.meeting_splits(selection)
    meetings = tuple(split_by_meeting)
    if (
        len(meetings) != EXPECTED_MEETING_COUNT
        or sum(split == "train" for split in split_by_meeting.values())
        != EXPECTED_TRAINING_MEETING_COUNT
        or sum(split == "development" for split in split_by_meeting.values())
        != EXPECTED_DEVELOPMENT_MEETING_COUNT
    ):
        raise PreparationError("AMI selection violates the frozen partition counts")

    freeze_path = snapshot / "DOWNLOAD_FREEZE.json"
    freeze = load_json(freeze_path, "download freeze")
    if (
        freeze.get("schemaVersion") != 1
        or freeze.get("selectionSHA256")
        != download_ami_snapshot.FROZEN_SELECTION_SHA256
        or freeze.get("meetingCount") != EXPECTED_MEETING_COUNT
        or freeze.get("trainingMeetingCount") != EXPECTED_TRAINING_MEETING_COUNT
        or freeze.get("developmentMeetingCount")
        != EXPECTED_DEVELOPMENT_MEETING_COUNT
    ):
        raise PreparationError("AMI download freeze violates the selection contract")
    reference = freeze.get("reference")
    audio_rows = freeze.get("audio")
    if not isinstance(reference, dict) or not isinstance(audio_rows, list):
        raise PreparationError("AMI download freeze is missing reference or audio rows")
    if (
        reference.get("revision") != selection["referenceRevision"]
        or reference.get("repository") != selection["referenceRepository"]
        or reference.get("subtree") != selection["referenceSubtree"]
        or reference.get("derivation") != selection["referenceDerivation"]
    ):
        raise PreparationError("AMI reference provenance is not frozen")
    reference_archive = resolve_snapshot_file(
        snapshot, reference.get("path"), "reference archive"
    )
    if sha256(reference_archive) != reference.get("sha256"):
        raise PreparationError("AMI reference archive hash differs from download freeze")
    reference_inventory = download_ami_snapshot.validate_reference_archive(
        reference_archive,
        meetings,
        str(selection["referenceRevision"]),
        str(selection["referenceSubtree"]),
    )
    member_by_meeting = reference_inventory["selectedRTTMMembers"]
    if not isinstance(member_by_meeting, dict):
        raise PreparationError("AMI reference inventory is malformed")

    audio_by_meeting: dict[str, tuple[Path, dict[str, object]]] = {}
    for raw in audio_rows:
        if not isinstance(raw, dict):
            raise PreparationError("AMI audio freeze row is not an object")
        meeting = raw.get("meetingId")
        if not isinstance(meeting, str) or meeting not in split_by_meeting:
            raise PreparationError("AMI audio freeze contains an unselected meeting")
        if meeting in audio_by_meeting:
            raise PreparationError(f"AMI audio freeze duplicates {meeting}")
        if raw.get("split") != split_by_meeting[meeting]:
            raise PreparationError(f"AMI audio split differs for {meeting}")
        audio_path = resolve_snapshot_file(snapshot, raw.get("path"), f"{meeting} audio")
        if sha256(audio_path) != raw.get("sha256"):
            raise PreparationError(f"AMI audio hash differs for {meeting}")
        audio_by_meeting[meeting] = (audio_path, raw)
    if set(audio_by_meeting) != set(meetings):
        raise PreparationError("AMI audio inventory does not exactly match selection")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        (temporary / "audio").mkdir()
        (temporary / "rttm").mkdir()
        rows: list[dict[str, object]] = []
        records: list[dict[str, object]] = []

        def normalize_meeting(
            meeting: str,
        ) -> tuple[str, Path, dict[str, object]]:
            audio_path, _ = audio_by_meeting[meeting]
            recording_id = (
                f"ami-{meeting.lower()}-{str(selection['audioChannel']).lower()}"
            )
            destination_audio = temporary / "audio" / f"{recording_id}.wav"
            metadata = normalize_audio(audio_path, destination_audio)
            return meeting, destination_audio, metadata

        with ThreadPoolExecutor(
            max_workers=NORMALIZE_WORKERS,
            thread_name_prefix="ami-normalize",
        ) as executor:
            normalized_audio = {
                meeting: (destination, metadata)
                for meeting, destination, metadata in executor.map(
                    normalize_meeting, meetings
                )
            }
        with zipfile.ZipFile(reference_archive) as archive:
            for meeting in meetings:
                _, raw_audio = audio_by_meeting[meeting]
                recording_id = (
                    f"ami-{meeting.lower()}-{str(selection['audioChannel']).lower()}"
                )
                destination_audio, audio_metadata = normalized_audio[meeting]
                duration = float(audio_metadata["durationSeconds"])
                member = member_by_meeting.get(meeting)
                if not isinstance(member, str):
                    raise PreparationError(f"AMI reference member is missing for {meeting}")
                turns = parse_rttm(archive.read(member), meeting, duration)
                destination_rttm = temporary / "rttm" / f"{recording_id}.rttm"
                destination_rttm.write_bytes(encode_rttm(recording_id, turns))
                split = split_by_meeting[meeting]
                rows.append(
                    {
                        "recording_id": recording_id,
                        "language": "en",
                        "split": split,
                        "group_id": f"ami-{meeting[:-1].lower()}",
                        "speaker_namespace": "ami-global",
                        "audio_path": str(
                            (output / "audio" / destination_audio.name).resolve()
                        ),
                        "rttm_path": str(
                            (output / "rttm" / destination_rttm.name).resolve()
                        ),
                    }
                )
                records.append(
                    {
                        "recordingId": recording_id,
                        "meetingId": meeting,
                        "split": split,
                        "durationSeconds": duration,
                        "speakerCount": len({turn.speaker for turn in turns}),
                        "speakers": sorted({turn.speaker for turn in turns}),
                        "sourceAudioSHA256": raw_audio["sha256"],
                        "sourceChannelCount": audio_metadata["sourceChannelCount"],
                        "preparedAudioSHA256": sha256(destination_audio),
                        "preparedChannelCount": 1,
                        "sourceReferenceMember": member,
                        "preparedRTTMSHA256": sha256(destination_rttm),
                    }
                )
        rows_bytes = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        ).encode()
        (temporary / "corpus_rows.jsonl").write_bytes(rows_bytes)
        prepared_freeze = {
            "schemaVersion": 1,
            "dataset": "AMI Meeting Corpus",
            "partition": selection["partition"],
            "selectionSHA256": download_ami_snapshot.FROZEN_SELECTION_SHA256,
            "audioChannel": selection["audioChannel"],
            "normalizeWorkers": NORMALIZE_WORKERS,
            "license": selection["license"],
            "referenceRepository": selection["referenceRepository"],
            "referenceRevision": selection["referenceRevision"],
            "referenceDerivation": selection["referenceDerivation"],
            "meetingCount": len(records),
            "trainingMeetingCount": sum(
                record["split"] == "train" for record in records
            ),
            "developmentMeetingCount": sum(
                record["split"] == "development" for record in records
            ),
            "records": records,
            "corpusRowsSHA256": hashlib.sha256(rows_bytes).hexdigest(),
        }
        (temporary / "freeze.json").write_text(
            json.dumps(prepared_freeze, indent=2, sort_keys=True) + "\n"
        )
        os.rename(temporary, output)
        return prepared_freeze
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = prepare(
        arguments.snapshot_root,
        arguments.selection,
        arguments.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (
        PreparationError,
        download_ami_snapshot.DownloadError,
        OSError,
        KeyError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        raise SystemExit(str(error)) from error
