#!/usr/bin/env python3
"""Reference-side development scorer used only for checkpoint selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


class ScoringError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def paired_development_duration(
    inference: dict[str, object],
    reference: dict[str, object],
    recording_id: str,
) -> float:
    duration = float(inference.get("duration", 0))
    reference_duration = float(reference.get("duration", 0))
    if (
        not math.isfinite(duration)
        or duration <= 0
        or abs(duration - reference_duration) > 0.01
    ):
        raise ScoringError(
            f"{recording_id}: inference/reference duration contract differs"
        )
    return duration


def resolve_path(value: object, base: Path) -> Path:
    if not isinstance(value, str):
        raise ScoringError("manifest path is missing")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise ScoringError(f"manifest asset does not exist: {path}")
    return path


def parse_rttm(path: Path, duration: float) -> list[tuple[str, float, float]]:
    segments: list[tuple[str, float, float]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            raise ScoringError(f"{path}:{line_number}: invalid RTTM")
        try:
            start = float(fields[3])
            segment_duration = float(fields[4])
        except ValueError as error:
            raise ScoringError(f"{path}:{line_number}: invalid RTTM time") from error
        end = min(duration, start + segment_duration)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ScoringError(f"{path}:{line_number}: invalid RTTM segment")
        if start < duration:
            segments.append((fields[7], start, end))
    return segments


def rasterize(
    segments: list[tuple[str, float, float]],
    labels: list[str],
    frame_count: int,
    frame_step: float,
    duration: float,
) -> np.ndarray:
    if len(labels) > 63:
        raise ScoringError("RTTM exceeds 63-speaker scorer capacity")
    index = {label: position for position, label in enumerate(labels)}
    masks = np.zeros(frame_count, dtype=np.uint64)
    for speaker, raw_start, raw_end in segments:
        start = max(0.0, raw_start)
        end = min(duration, raw_end)
        if start >= end:
            continue
        first = max(0, math.ceil(start / frame_step - 0.5))
        end_exclusive = min(frame_count, math.ceil(end / frame_step - 0.5))
        if first < end_exclusive:
            masks[first:end_exclusive] |= np.uint64(1) << np.uint64(index[speaker])
    return masks


def collar_mask(
    reference: list[tuple[str, float, float]],
    frame_count: int,
    frame_step: float,
    collar: float,
) -> np.ndarray:
    result = np.ones(frame_count, dtype=np.bool_)
    half = collar / 2
    for _, start, end in reference:
        for boundary in (start, end):
            first = max(0, math.floor((boundary - half) / frame_step))
            end_exclusive = min(frame_count, math.ceil((boundary + half) / frame_step))
            result[first:end_exclusive] = False
    return result


def single_speaker_indices(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nonzero = masks != 0
    singleton = nonzero & ((masks & (masks - np.uint64(1))) == 0)
    indices = np.full(masks.shape[0], -1, dtype=np.int16)
    values = masks[singleton]
    for bit in range(63):
        matches = values == (np.uint64(1) << np.uint64(bit))
        if matches.any():
            positions = np.flatnonzero(singleton)[matches]
            indices[positions] = bit
    return singleton, indices


def nearest_filled_speakers(masks: np.ndarray) -> np.ndarray:
    _, speakers = single_speaker_indices(masks)
    # Overlap follows Swift's trailingZeroBitCount rule: lowest sorted speaker index.
    overlap = (masks != 0) & (speakers < 0)
    if overlap.any():
        for bit in range(63):
            matches = overlap & ((masks & (np.uint64(1) << np.uint64(bit))) != 0)
            speakers[matches & (speakers < 0)] = bit
    previous_speaker = -1
    previous_frame = -1
    previous_identity = np.full(masks.shape[0], -1, dtype=np.int16)
    previous_distance = np.full(masks.shape[0], np.iinfo(np.int32).max, dtype=np.int32)
    for frame in range(masks.shape[0]):
        if speakers[frame] >= 0:
            previous_speaker = int(speakers[frame])
            previous_frame = frame
        elif previous_speaker >= 0:
            previous_identity[frame] = previous_speaker
            previous_distance[frame] = frame - previous_frame
    next_speaker = -1
    next_frame = masks.shape[0]
    for frame in range(masks.shape[0] - 1, -1, -1):
        if speakers[frame] >= 0:
            next_speaker = int(speakers[frame])
            next_frame = frame
            continue
        before_distance = int(previous_distance[frame])
        after_distance = next_frame - frame if next_speaker >= 0 else np.iinfo(np.int32).max
        if before_distance < after_distance:
            speakers[frame] = previous_identity[frame]
        elif after_distance < before_distance:
            speakers[frame] = next_speaker
        else:
            choices = [value for value in (int(previous_identity[frame]), next_speaker) if value >= 0]
            speakers[frame] = min(choices) if choices else -1
    return speakers


def attribution_accuracy(
    reference_path: Path,
    hypothesis_path: Path,
    duration: float = 3600.0,
    frame_step: float = 0.01,
    collar: float = 0.25,
) -> dict[str, object]:
    reference = parse_rttm(reference_path, duration)
    hypothesis = parse_rttm(hypothesis_path, duration)
    reference_labels = sorted({speaker for speaker, _, _ in reference})
    hypothesis_labels = sorted({speaker for speaker, _, _ in hypothesis})
    frame_count = math.floor(duration / frame_step)
    reference_masks = rasterize(
        reference, reference_labels, frame_count, frame_step, duration
    )
    hypothesis_masks = rasterize(
        hypothesis, hypothesis_labels, frame_count, frame_step, duration
    )
    scorable = collar_mask(reference, frame_count, frame_step, collar)
    reference_singleton, reference_index = single_speaker_indices(reference_masks)
    scored = scorable & reference_singleton
    filled_hypothesis = nearest_filled_speakers(hypothesis_masks)
    overlap = np.zeros((len(hypothesis_labels), len(reference_labels)), dtype=np.int64)
    valid_hypothesis = scored & (filled_hypothesis >= 0)
    np.add.at(
        overlap,
        (filled_hypothesis[valid_hypothesis], reference_index[valid_hypothesis]),
        1,
    )
    assignment = np.full(len(hypothesis_labels), -1, dtype=np.int16)
    if overlap.size:
        size = max(overlap.shape)
        maximum = int(overlap.max(initial=0))
        costs = np.full((size, size), maximum, dtype=np.int64)
        costs[: overlap.shape[0], : overlap.shape[1]] = maximum - overlap
        rows, columns = linear_sum_assignment(costs)
        for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
            if row < overlap.shape[0] and column < overlap.shape[1] and overlap[row, column] > 0:
                assignment[row] = column
    if assignment.size:
        correct = valid_hypothesis & (
            assignment[filled_hypothesis.clip(min=0)] == reference_index
        )
    else:
        correct = np.zeros(frame_count, dtype=np.bool_)
    scored_frames = int(scored.sum())
    correct_frames = int(correct.sum())
    return {
        "value": correct_frames / scored_frames if scored_frames else 0.0,
        "correctAttributedSeconds": correct_frames * frame_step,
        "scoredReferenceSeconds": scored_frames * frame_step,
        "referenceSpeakerCount": len(reference_labels),
        "detectedSpeakerCount": len(hypothesis_labels),
        "attributionMapping": {
            hypothesis_labels[row]: reference_labels[int(column)]
            for row, column in enumerate(assignment)
            if column >= 0
        },
    }


def atomic_json(path: Path, value: object) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    inference_path = arguments.inference_manifest.resolve()
    reference_path = arguments.reference_manifest.resolve()
    predictions = arguments.predictions.resolve()
    output = arguments.output.resolve()
    if output.exists():
        raise ScoringError(f"output already exists: {output}")
    inference_rows = read_jsonl(inference_path)
    reference_rows = read_jsonl(reference_path)
    inference_by_id = {str(row["recording_id"]): row for row in inference_rows}
    reference_by_id = {str(row["recording_id"]): row for row in reference_rows}
    if len(inference_by_id) != len(inference_rows) or inference_by_id.keys() != reference_by_id.keys():
        raise ScoringError("inference/reference manifests are not one-to-one")
    forbidden = ("rttm_filepath", "rttm_path", "num_speakers")
    if any(any(row.get(key) is not None for key in forbidden) for row in inference_rows):
        raise ScoringError("inference manifest contains reference information")
    scores: list[dict[str, object]] = []
    for recording_id in sorted(inference_by_id):
        inference = inference_by_id[recording_id]
        reference = reference_by_id[recording_id]
        duration = paired_development_duration(
            inference,
            reference,
            recording_id,
        )
        reference_rttm = resolve_path(reference.get("rttm_filepath"), reference_path.parent)
        hypothesis_rttm = predictions / f"{recording_id}.rttm"
        if not hypothesis_rttm.is_file():
            raise ScoringError(f"missing prediction: {hypothesis_rttm}")
        evaluation = attribution_accuracy(
            reference_rttm,
            hypothesis_rttm,
            duration=duration,
        )
        scores.append(
            {
                "recordingId": recording_id,
                "language": inference["language"],
                "referenceRTTMSHA256": sha256(reference_rttm),
                "hypothesisRTTMSHA256": sha256(hypothesis_rttm),
                **evaluation,
            }
        )
    summary = {
        "schemaVersion": 1,
        "metric": "mask_speaker_attribution_accuracy_v1",
        "scope": "development-checkpoint-selection",
        "inferenceManifestSHA256": sha256(inference_path),
        "referenceManifestSHA256": sha256(reference_path),
        "minimumRecordingScore": min(float(score["value"]) for score in scores),
        "recordings": scores,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ScoringError, OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
