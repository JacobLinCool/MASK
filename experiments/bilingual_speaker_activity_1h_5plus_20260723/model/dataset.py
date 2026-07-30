"""Datasets for local audio training and cached long-context training."""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset

from .powerset import ActiveSubsetSpace


SAMPLE_RATE_HZ = 16000
SPEAKER_CAPACITY = 10


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class LocalExample:
    audio: torch.Tensor
    reference_activity: torch.Tensor
    frame_mask: torch.Tensor
    reference_speaker_count: int
    reference_speaker_labels: torch.Tensor
    recording_id: str
    offset_seconds: float


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(f"{path}:{line_number}: invalid JSON") from error
        if not isinstance(row, dict):
            raise DatasetError(f"{path}:{line_number}: expected object")
        rows.append(row)
    if not rows:
        raise DatasetError(f"{path}: empty dataset")
    return rows


def load_pcm16_segment(path: Path, offset_seconds: float, duration_seconds: float) -> torch.Tensor:
    with wave.open(str(path), "rb") as source:
        properties = (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
            source.getcomptype(),
        )
        if properties != (1, 2, SAMPLE_RATE_HZ, "NONE"):
            raise DatasetError(f"{path}: invalid audio properties {properties}")
        start = round(offset_seconds * SAMPLE_RATE_HZ)
        sample_count = round(duration_seconds * SAMPLE_RATE_HZ)
        if start < 0 or start + sample_count > source.getnframes():
            raise DatasetError(f"{path}: requested audio segment is outside file")
        source.setpos(start)
        content = bytearray(source.readframes(sample_count))
    audio = torch.frombuffer(content, dtype=torch.int16).clone().to(dtype=torch.float32)
    return audio / 32768.0


class LocalWindowDataset(Dataset[LocalExample]):
    def __init__(
        self,
        manifest: Path,
        speaker_vocabulary: dict[str, int] | None = None,
        speaker_capacity: int = SPEAKER_CAPACITY,
    ) -> None:
        self.rows = read_jsonl(manifest)
        self.space = ActiveSubsetSpace(speaker_capacity, 2)
        speakers = sorted(
            {
                str(speaker)
                for row in self.rows
                for speaker in row.get("globalSpeakerIds", [])
            }
        )
        self.speaker_vocabulary = (
            dict(speaker_vocabulary)
            if speaker_vocabulary is not None
            else {speaker: index for index, speaker in enumerate(speakers)}
        )
        unknown = [speaker for speaker in speakers if speaker not in self.speaker_vocabulary]
        if unknown:
            raise DatasetError(f"manifest contains speakers outside frozen vocabulary: {unknown[:3]}")
        self.state_matrix = torch.tensor(self.space.state_matrix(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> LocalExample:
        row = self.rows[index]
        if row.get("schemaVersion") != 1:
            raise DatasetError("unsupported local-window schema")
        class_indices = torch.tensor(row["powersetClassIndices"], dtype=torch.long)
        if class_indices.numel() != int(row["frameCount"]):
            raise DatasetError("powerset target length does not match frame count")
        if class_indices.min() < 0 or class_indices.max() >= self.space.class_count:
            raise DatasetError("powerset target is outside the frozen class space")
        reference_activity = self.state_matrix.index_select(0, class_indices)
        frame_mask = torch.ones(class_indices.shape[0], dtype=torch.bool)
        ignored = torch.tensor(row["ignoredFrameIndices"], dtype=torch.long)
        if ignored.numel():
            frame_mask[ignored] = False
        speaker_ids = [str(value) for value in row["globalSpeakerIds"]]
        labels = torch.full((self.space.speaker_capacity,), -1, dtype=torch.long)
        for slot, speaker_id in enumerate(speaker_ids):
            labels[slot] = self.speaker_vocabulary[speaker_id]
        return LocalExample(
            audio=load_pcm16_segment(
                Path(str(row["audioPath"])),
                float(row["offsetSeconds"]),
                float(row["durationSeconds"]),
            ),
            reference_activity=reference_activity,
            frame_mask=frame_mask,
            reference_speaker_count=int(row["localSpeakerCount"]),
            reference_speaker_labels=labels,
            recording_id=str(row["recordingId"]),
            offset_seconds=float(row["offsetSeconds"]),
        )


def local_collate(examples: Sequence[LocalExample]) -> dict[str, object]:
    if not examples:
        raise DatasetError("cannot collate an empty batch")
    maximum_samples = max(example.audio.shape[0] for example in examples)
    maximum_frames = max(example.reference_activity.shape[0] for example in examples)
    capacity = examples[0].reference_activity.shape[1]
    audio = torch.zeros(len(examples), maximum_samples)
    sample_lengths = torch.empty(len(examples), dtype=torch.long)
    activity = torch.zeros(len(examples), maximum_frames, capacity)
    frame_mask = torch.zeros(len(examples), maximum_frames, dtype=torch.bool)
    speaker_count = torch.empty(len(examples), dtype=torch.long)
    speaker_labels = torch.stack(
        [example.reference_speaker_labels for example in examples], dim=0
    )
    for index, example in enumerate(examples):
        sample_length = example.audio.shape[0]
        frame_length = example.reference_activity.shape[0]
        audio[index, :sample_length] = example.audio
        sample_lengths[index] = sample_length
        activity[index, :frame_length] = example.reference_activity
        frame_mask[index, :frame_length] = example.frame_mask
        speaker_count[index] = example.reference_speaker_count
    return {
        "audio": audio,
        "sampleLengths": sample_lengths,
        "referenceActivity": activity,
        "frameMask": frame_mask,
        "referenceSpeakerCount": speaker_count,
        "referenceSpeakerLabels": speaker_labels,
        "recordingIds": [example.recording_id for example in examples],
        "offsetSeconds": torch.tensor(
            [example.offset_seconds for example in examples], dtype=torch.float64
        ),
    }


@dataclass(frozen=True)
class CachedRecording:
    frames: torch.Tensor
    frame_times: torch.Tensor
    local_observations: torch.Tensor
    observation_window_ids: torch.Tensor
    observation_window_starts: torch.Tensor
    observation_reference_speakers: torch.Tensor | None
    recording_id: str
    duration_seconds: float


def load_cached_recording(path: Path, reference_allowed: bool) -> CachedRecording:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "schemaVersion",
        "architectureId",
        "recordingId",
        "durationSeconds",
        "frames",
        "frameTimes",
        "localObservations",
        "observationWindowIds",
        "observationWindowStartSeconds",
    }
    missing = required - payload.keys()
    if missing:
        raise DatasetError(f"{path}: missing cache fields {sorted(missing)}")
    if payload["schemaVersion"] != 1:
        raise DatasetError(f"{path}: unsupported cache schema")
    reference = payload.get("observationReferenceSpeakers")
    if not reference_allowed and reference is not None:
        raise DatasetError(f"{path}: inference cache illegally contains reference identities")
    return CachedRecording(
        frames=payload["frames"],
        frame_times=payload["frameTimes"],
        local_observations=payload["localObservations"],
        observation_window_ids=payload["observationWindowIds"],
        observation_window_starts=payload["observationWindowStartSeconds"],
        observation_reference_speakers=reference,
        recording_id=str(payload["recordingId"]),
        duration_seconds=float(payload["durationSeconds"]),
    )


def freeze_speaker_vocabulary(datasets: Iterable[LocalWindowDataset], output: Path) -> None:
    speakers = sorted(
        {speaker for dataset in datasets for speaker in dataset.speaker_vocabulary}
    )
    content = {
        "schemaVersion": 1,
        "speakers": {speaker: index for index, speaker in enumerate(speakers)},
    }
    output.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
