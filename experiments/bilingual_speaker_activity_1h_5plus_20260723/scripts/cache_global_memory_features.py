#!/usr/bin/env python3
"""Cache full-recording WavLM frames and anonymous EEND-VC observations."""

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

import torch
from torch import nn


EXPERIMENT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(EXPERIMENT))

from model.architecture import LocalPowersetEEND, WavLMFrameEncoder
from model.losses import pit_targets
from model.timing import SAMPLE_RATE_HZ, frame_centers, receptive_field_samples


LOCAL_WINDOW_SECONDS = 16.0
LOCAL_HOP_SECONDS = 8.0
SPEAKER_CAPACITY = 10


class CacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class Segment:
    speaker: str
    start: float
    end: float


class LocalModel(nn.Module):
    def __init__(self, model_id: str, revision: str) -> None:
        super().__init__()
        self.frame_encoder = WavLMFrameEncoder(model_id, revision)
        self.local = LocalPowersetEEND()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as source:
        properties = (
            source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()
        )
        if properties != (1, 2, SAMPLE_RATE_HZ, "NONE"):
            raise CacheError(f"{path}: invalid audio properties {properties}")
        return source.getnframes() / SAMPLE_RATE_HZ


def load_audio(path: Path, start: float, duration: float) -> torch.Tensor:
    with wave.open(str(path), "rb") as source:
        first_sample = round(start * SAMPLE_RATE_HZ)
        sample_count = round(duration * SAMPLE_RATE_HZ)
        source.setpos(first_sample)
        content = bytearray(source.readframes(sample_count))
    if len(content) != sample_count * 2:
        raise CacheError(f"{path}: short read at {start:.3f}")
    return torch.frombuffer(content, dtype=torch.int16).clone().float() / 32768.0


def read_rttm(path: Path, duration: float) -> list[Segment]:
    segments: list[Segment] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            raise CacheError(f"{path}:{line_number}: invalid RTTM")
        start = float(fields[3])
        end = start + float(fields[4])
        if start < 0 or end <= start or end > duration + 0.01:
            raise CacheError(f"{path}:{line_number}: interval outside audio")
        segments.append(Segment(fields[7], start, min(end, duration)))
    if not segments:
        raise CacheError(f"{path}: no speech")
    return segments


def window_starts(duration: float) -> tuple[float, ...]:
    if duration < LOCAL_WINDOW_SECONDS:
        raise CacheError("recording is shorter than the local EEND window")
    count = math.floor((duration - LOCAL_WINDOW_SECONDS) / LOCAL_HOP_SECONDS) + 1
    starts = [index * LOCAL_HOP_SECONDS for index in range(count)]
    final = duration - LOCAL_WINDOW_SECONDS
    if final - starts[-1] > 1e-6:
        starts.append(final)
    return tuple(starts)


def triangular_weights(times: torch.Tensor, duration: float) -> torch.Tensor:
    half = duration / 2
    return (1 - (times - half).abs() / half).clamp_min(1e-3)


def reference_window(
    segments: list[Segment], start: float, duration: float, centers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    end = start + duration
    overlapping = [segment for segment in segments if segment.start < end and segment.end > start]
    first: dict[str, float] = {}
    for segment in overlapping:
        first[segment.speaker] = min(
            max(start, segment.start), first.get(segment.speaker, max(start, segment.start))
        )
    speakers = sorted(first, key=lambda speaker: (first[speaker], speaker))
    if len(speakers) > SPEAKER_CAPACITY:
        raise CacheError("local reference speaker count exceeds architecture capacity")
    index = {speaker: slot for slot, speaker in enumerate(speakers)}
    activity = torch.zeros(centers.shape[0], SPEAKER_CAPACITY)
    absolute_times = centers + start
    for segment in overlapping:
        active = (absolute_times >= segment.start) & (absolute_times < segment.end)
        activity[active, index[segment.speaker]] = 1
    valid = activity.sum(dim=-1) <= 2
    return activity, valid, speakers


def full_reference(
    segments: list[Segment], duration: float, times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    speakers = sorted({segment.speaker for segment in segments})
    if len(speakers) > SPEAKER_CAPACITY:
        raise CacheError("recording reference speaker count exceeds architecture capacity")
    index = {speaker: slot for slot, speaker in enumerate(speakers)}
    activity = torch.zeros(times.shape[0], SPEAKER_CAPACITY, dtype=torch.uint8)
    for segment in segments:
        active = (times >= segment.start) & (times < segment.end)
        activity[active, index[segment.speaker]] = 1
    valid = activity.sum(dim=-1) <= 2
    return activity, valid, speakers


def resolve_recording(row: dict[str, object], base: Path, inference: bool) -> dict[str, object]:
    audio_value = row.get("audio_filepath", row.get("audio_path"))
    if not isinstance(audio_value, str):
        raise CacheError("recording manifest row has no audio path")
    audio = Path(audio_value)
    if not audio.is_absolute():
        audio = base / audio
    audio = audio.resolve()
    if not audio.is_file():
        raise CacheError(f"audio does not exist: {audio}")
    rttm_value = row.get("rttm_filepath", row.get("rttm_path"))
    if inference and any(
        field in row
        for field in (
            "num_speakers",
            "oracle_num_speakers",
            "reference_rttm",
            "rttm_filepath",
            "rttm_path",
            "speaker_count",
        )
    ):
        raise CacheError("inference manifest contains a reference-bearing field")
    rttm = None
    if rttm_value is not None:
        rttm = Path(str(rttm_value))
        if not rttm.is_absolute():
            rttm = base / rttm
        rttm = rttm.resolve()
        if not rttm.is_file():
            raise CacheError(f"RTTM does not exist: {rttm}")
    if not inference and rttm is None:
        raise CacheError("training cache requires RTTM")
    return {
        "recordingId": str(row.get("recording_id", row.get("recordingId", audio.stem))),
        "language": str(row.get("language", "unknown")),
        "audio": audio,
        "rttm": rttm,
    }


def cache_recording(
    model: LocalModel,
    recording: dict[str, object],
    device: torch.device,
    inference: bool,
) -> dict[str, object]:
    audio_path = recording["audio"]
    duration = read_wav_duration(audio_path)
    starts = window_starts(duration)
    local_centers = torch.tensor(frame_centers(LOCAL_WINDOW_SECONDS), dtype=torch.float64)
    receptive_field, jump = receptive_field_samples()
    first_center = (receptive_field - 1) / (2 * SAMPLE_RATE_HZ)
    frame_step = jump / SAMPLE_RATE_HZ
    full_frame_count = math.floor((duration - first_center) / frame_step) + 1
    full_times = first_center + torch.arange(full_frame_count, dtype=torch.float64) * frame_step
    frame_sum = torch.zeros(full_frame_count, 256, dtype=torch.float32)
    frame_weight = torch.zeros(full_frame_count, dtype=torch.float32)
    observations: list[torch.Tensor] = []
    observation_windows: list[int] = []
    observation_window_starts: list[float] = []
    observation_references: list[int] = []
    reference_segments = (
        read_rttm(recording["rttm"], duration) if recording["rttm"] is not None else None
    )
    global_reference_speakers = (
        sorted({segment.speaker for segment in reference_segments})
        if reference_segments is not None
        else []
    )
    global_reference_index = {
        speaker: index for index, speaker in enumerate(global_reference_speakers)
    }

    model.eval()
    with torch.inference_mode():
        for window_id, start in enumerate(starts):
            audio = load_audio(audio_path, start, LOCAL_WINDOW_SECONDS).unsqueeze(0).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                frames, padding_mask = model.frame_encoder(
                    audio, torch.tensor([audio.shape[1]], device=device)
                )
                local = model.local(frames, padding_mask)
            frames_cpu = frames[0].float().cpu()
            if frames_cpu.shape[0] != local_centers.shape[0]:
                raise CacheError("WavLM frame count differs from frozen timing contract")
            absolute_times = local_centers + start
            full_indices = torch.round((absolute_times - first_center) / frame_step).long()
            timing_error = (full_times.index_select(0, full_indices) - absolute_times).abs()
            if float(timing_error.max()) > frame_step / 2 + 1e-7:
                raise CacheError("local feature frames cannot be aligned to recording grid")
            weights = triangular_weights(local_centers, LOCAL_WINDOW_SECONDS).float()
            frame_sum.index_add_(0, full_indices, frames_cpu * weights.unsqueeze(1))
            frame_weight.index_add_(0, full_indices, weights)

            predicted_count = int(local.local_count[0].item())
            mass = local.subsets.marginals[0].sum(dim=0)
            selected = mass.argsort(descending=True)[:predicted_count]
            selected_profiles = local.profiles[0].index_select(0, selected).float().cpu()
            selected_references = [-1] * predicted_count
            if reference_segments is not None:
                reference_activity, valid, local_reference_speakers = reference_window(
                    reference_segments, start, LOCAL_WINDOW_SECONDS, local_centers
                )
                targets = pit_targets(
                    local.subsets.marginals.float().cpu(),
                    reference_activity.unsqueeze(0),
                    torch.tensor([len(local_reference_speakers)]),
                    model.local.subset_head.state_matrix.cpu(),
                    valid.unsqueeze(0),
                )
                prediction_to_reference = {
                    int(prediction): reference
                    for reference, prediction in enumerate(
                        targets.reference_to_prediction[0].tolist()
                    )
                    if prediction >= 0
                }
                selected_references = [
                    global_reference_index[local_reference_speakers[prediction_to_reference[int(slot)]]]
                    if int(slot) in prediction_to_reference
                    else -1
                    for slot in selected.tolist()
                ]
            observations.extend(selected_profiles)
            observation_windows.extend([window_id] * predicted_count)
            observation_window_starts.extend([start] * predicted_count)
            observation_references.extend(selected_references)

    if (frame_weight == 0).any():
        missing = int((frame_weight == 0).sum())
        raise CacheError(f"full recording grid has {missing} uncovered feature frames")
    if not observations:
        raise CacheError("local model emitted no speaker observation for recording")
    payload: dict[str, object] = {
        "schemaVersion": 1,
        "architectureId": "mask_global_memory_eend_vc_v1",
        "recordingId": recording["recordingId"],
        "language": recording["language"],
        "durationSeconds": duration,
        "frames": (frame_sum / frame_weight.unsqueeze(1)).to(dtype=torch.float16),
        "frameTimes": full_times,
        "localObservations": torch.stack(observations).to(dtype=torch.float16),
        "observationWindowIds": torch.tensor(observation_windows, dtype=torch.long),
        "observationWindowStartSeconds": torch.tensor(
            observation_window_starts, dtype=torch.float64
        ),
    }
    if not inference:
        assert reference_segments is not None
        activity, valid, speakers = full_reference(reference_segments, duration, full_times)
        payload.update(
            {
                "referenceActivity": activity,
                "referenceFrameMask": valid,
                "referenceSpeakerIds": speakers,
                "referenceSpeakerCount": len(speakers),
                "observationReferenceSpeakers": torch.tensor(
                    observation_references, dtype=torch.long
                ),
                "observationReferenceMask": torch.tensor(
                    [value >= 0 for value in observation_references], dtype=torch.bool
                ),
            }
        )
    return payload


def atomic_save(payload: object, path: Path) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--local-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("training", "inference"), required=True)
    arguments = parser.parse_args()
    if not torch.cuda.is_available():
        raise CacheError("CUDA is required for feature caching")
    output = arguments.output.resolve()
    if output.exists():
        raise CacheError(f"output already exists: {output}")
    output.mkdir(parents=True)
    checkpoint_path = arguments.local_checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architectureId") != "mask_global_memory_eend_vc_v1":
        raise CacheError("local checkpoint has wrong architecture")
    model = LocalModel(checkpoint["wavlmModelId"], checkpoint["wavlmRevision"])
    model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device("cuda")
    model.to(device)
    manifest = arguments.manifest.resolve()
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    inference = arguments.mode == "inference"
    evidence: list[dict[str, object]] = []
    seen: set[str] = set()
    for raw in rows:
        recording = resolve_recording(raw, manifest.parent, inference)
        recording_id = recording["recordingId"]
        if recording_id in seen:
            raise CacheError(f"duplicate recording id: {recording_id}")
        seen.add(recording_id)
        payload = cache_recording(model, recording, device, inference)
        destination = output / f"{recording_id}.pt"
        atomic_save(payload, destination)
        evidence.append(
            {
                "recordingId": recording_id,
                "path": destination.name,
                "sha256": sha256(destination),
                "referenceIncluded": not inference,
            }
        )
        print(json.dumps(evidence[-1], sort_keys=True), flush=True)
    freeze = {
        "schemaVersion": 1,
        "architectureId": "mask_global_memory_eend_vc_v1",
        "mode": arguments.mode,
        "localCheckpointSHA256": sha256(checkpoint_path),
        "sourceManifestSHA256": sha256(manifest),
        "recordings": evidence,
    }
    (output / "CACHE_FREEZE.json").write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    try:
        main()
    except (CacheError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
