#!/usr/bin/env python3
"""Reference-free one-hour inference for the frozen global-memory architecture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from torch import nn


EXPERIMENT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(EXPERIMENT))

from model.architecture import FullSpeakerResegmenter, GlobalSpeakerMemory
from model.dataset import CachedRecording, load_cached_recording


WINDOW_FRAMES = 3200
HOP_FRAMES = 2400
OVERLAP_FRAMES = WINDOW_FRAMES - HOP_FRAMES


class InferenceError(RuntimeError):
    pass


class GlobalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.memory = GlobalSpeakerMemory()
        self.resegmenter = FullSpeakerResegmenter()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def window_starts(frame_count: int) -> tuple[int, ...]:
    if frame_count <= WINDOW_FRAMES:
        return (0,)
    count = math.floor((frame_count - WINDOW_FRAMES) / HOP_FRAMES) + 1
    starts = [index * HOP_FRAMES for index in range(count)]
    final = frame_count - WINDOW_FRAMES
    if final > starts[-1]:
        starts.append(final)
    return tuple(starts)


def triangular_weights(frame_count: int, device: torch.device) -> torch.Tensor:
    if frame_count == 1:
        return torch.ones(1, device=device)
    positions = torch.linspace(-1, 1, frame_count, device=device)
    return (1 - positions.abs()).clamp_min(1e-3)


def decode_pass(
    model: GlobalModel,
    frames: torch.Tensor,
    profiles: torch.Tensor,
    speaker_count: torch.Tensor,
) -> torch.Tensor:
    total_frames = frames.shape[1]
    probability_sum = torch.zeros(
        1,
        total_frames,
        model.resegmenter.subset_head.space.class_count,
        device=frames.device,
        dtype=torch.float32,
    )
    weight_sum = torch.zeros(1, total_frames, 1, device=frames.device)
    state = None
    for index, start in enumerate(window_starts(total_frames)):
        end = min(start + WINDOW_FRAMES, total_frames)
        window = frames[:, start:end]
        state_mask = torch.zeros(1, end - start, dtype=torch.bool, device=frames.device)
        if index > 0:
            state_mask[:, : min(OVERLAP_FRAMES, end - start)] = True
        output = model.resegmenter(
            window,
            profiles,
            speaker_count,
            state=state,
            padding_mask=state_mask,
            update_profiles=False,
        )
        state = output.state
        weights = triangular_weights(end - start, frames.device).view(1, -1, 1)
        probability_sum[:, start:end] += output.subsets.probabilities.float() * weights
        weight_sum[:, start:end] += weights
    if (weight_sum == 0).any():
        raise InferenceError("posterior fusion left uncovered frames")
    return probability_sum / weight_sum


def infer_recording(model: GlobalModel, cached: CachedRecording, device: torch.device) -> tuple[
    torch.Tensor, int
]:
    observations = cached.local_observations.float().unsqueeze(0).to(device)
    observation_mask = torch.ones(
        1, observations.shape[1], dtype=torch.bool, device=device
    )
    window_ids = cached.observation_window_ids.unsqueeze(0).to(device)
    frames = cached.frames.float().unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        memory = model.memory(observations, observation_mask, window_ids)
        first_probabilities = decode_pass(
            model, frames, memory.profiles, memory.speaker_count
        )
        state_matrix = model.resegmenter.subset_head.state_matrix.to(
            device=device, dtype=first_probabilities.dtype
        )
        first_marginals = torch.einsum(
            "bts,sk->btk", first_probabilities, state_matrix
        )
        refined_profiles = model.resegmenter.update_profiles(
            frames, first_marginals, memory.profiles
        )
        second_probabilities = decode_pass(
            model, frames, refined_profiles, memory.speaker_count
        )
    return second_probabilities[0].argmax(dim=-1).cpu(), int(memory.speaker_count.item())


def rttm_text(
    recording_id: str,
    decoded_classes: torch.Tensor,
    speaker_count: int,
    frame_times: torch.Tensor,
    duration_seconds: float,
    state_matrix: torch.Tensor,
) -> str:
    activity = state_matrix.index_select(0, decoded_classes).bool()
    if activity.shape[1] < speaker_count:
        raise InferenceError("decoded activity has fewer slots than predicted count")
    if frame_times.numel() > 1:
        step = float((frame_times[1] - frame_times[0]).item())
    else:
        step = 0.02
    rows: list[tuple[float, str]] = []
    for speaker in range(speaker_count):
        values = activity[:, speaker]
        padded = torch.cat(
            (
                torch.tensor([False]),
                values,
                torch.tensor([False]),
            )
        )
        changes = torch.nonzero(padded[1:] != padded[:-1], as_tuple=False).squeeze(1)
        for start_index, end_index in changes.reshape(-1, 2).tolist():
            start = max(0.0, float(frame_times[start_index]) - step / 2)
            end = min(duration_seconds, float(frame_times[end_index - 1]) + step / 2)
            if end <= start:
                continue
            speaker_id = f"S{speaker + 1:02d}"
            rows.append(
                (
                    start,
                    f"SPEAKER {recording_id} 1 {start:.6f} {end - start:.6f} "
                    f"<NA> <NA> {speaker_id} <NA> <NA>",
                )
            )
    return "\n".join(row for _, row in sorted(rows)) + ("\n" if rows else "")


def atomic_text(path: Path, content: str) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        temporary.write_text(content)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-directory", type=Path, required=True)
    parser.add_argument("--global-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if not torch.cuda.is_available():
        raise InferenceError("CUDA is required for full-recording inference")
    output = arguments.output.resolve()
    if output.exists():
        raise InferenceError(f"output already exists: {output}")
    output.mkdir(parents=True)
    checkpoint_path = arguments.global_checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architectureId") != "mask_global_memory_eend_vc_v1":
        raise InferenceError("global checkpoint has wrong architecture")
    model = GlobalModel()
    model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device("cuda")
    model.to(device).eval()
    cache_directory = arguments.cache_directory.resolve()
    freeze_path = cache_directory / "CACHE_FREEZE.json"
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("mode") != "inference":
        raise InferenceError("inference requires a reference-free cache")
    evidence: list[dict[str, object]] = []
    state_matrix = model.resegmenter.subset_head.state_matrix.cpu()
    for item in freeze["recordings"]:
        cache_path = cache_directory / item["path"]
        if sha256(cache_path) != item["sha256"]:
            raise InferenceError(f"cache hash mismatch: {cache_path}")
        cached = load_cached_recording(cache_path, reference_allowed=False)
        decoded, count = infer_recording(model, cached, device)
        destination = output / f"{cached.recording_id}.rttm"
        atomic_text(
            destination,
            rttm_text(
                cached.recording_id,
                decoded,
                count,
                cached.frame_times,
                cached.duration_seconds,
                state_matrix,
            ),
        )
        record = {
            "recordingId": cached.recording_id,
            "predictedSpeakerCount": count,
            "rttmPath": destination.name,
            "rttmSHA256": sha256(destination),
            "referenceAvailableAtInference": False,
        }
        evidence.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
    completion = {
        "schemaVersion": 1,
        "architectureId": "mask_global_memory_eend_vc_v1",
        "decode": "categorical-argmax",
        "fixedPassCount": 2,
        "globalCheckpointSHA256": sha256(checkpoint_path),
        "inferenceCacheFreezeSHA256": sha256(freeze_path),
        "recordings": evidence,
    }
    (output / "INFERENCE_COMPLETE.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    try:
        main()
    except (InferenceError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
