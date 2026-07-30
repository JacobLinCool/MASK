#!/usr/bin/env python3
"""Create deterministic EEND-VC window labels and length-curriculum indices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable

import prepare_corpus

import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))

from model.timing import SAMPLE_RATE_HZ, frame_centers


FRAME_RATE_HZ = 50
LOCAL_WINDOW_SECONDS = 16.0
LOCAL_HOP_SECONDS = 8.0
SPEAKER_CAPACITY = 10
MAXIMUM_OVERLAP = 2
CURRICULUM_SECONDS = (64, 256, 1024, 1600)


class PreparationError(ValueError):
    pass


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def encode_jsonl(rows: Iterable[dict[str, object]]) -> bytes:
    return "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows
    ).encode()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def window_starts(duration: float, window: float, hop: float) -> tuple[float, ...]:
    if duration <= 0 or window <= 0 or hop <= 0:
        raise PreparationError("durations and hop must be positive")
    if duration <= window:
        return (0.0,)
    count = math.floor((duration - window) / hop) + 1
    starts = [index * hop for index in range(count)]
    final_start = duration - window
    if final_start - starts[-1] > 1e-6:
        starts.append(final_start)
    return tuple(starts)


def local_window_row(
    record: prepare_corpus.Recording, start: float
) -> tuple[dict[str, object], Counter[str]]:
    end = min(start + LOCAL_WINDOW_SECONDS, record.duration_seconds)
    centers = frame_centers(end - start)
    frame_count = len(centers)
    overlapping = [
        segment
        for segment in record.rttm_segments
        if segment.start < end and segment.end > start
    ]
    first_appearance: dict[str, float] = {}
    for segment in overlapping:
        clipped_start = max(start, segment.start)
        first_appearance[segment.speaker_id] = min(
            clipped_start, first_appearance.get(segment.speaker_id, clipped_start)
        )
    speaker_ids = sorted(first_appearance, key=lambda item: (first_appearance[item], item))
    if len(speaker_ids) > SPEAKER_CAPACITY:
        raise PreparationError(
            f"{record.recording_id}@{start:.3f}: {len(speaker_ids)} local speakers exceeds "
            f"capacity {SPEAKER_CAPACITY}"
        )
    speaker_index = {speaker_id: index for index, speaker_id in enumerate(speaker_ids)}
    active: list[set[int]] = [set() for _ in centers]
    for segment in overlapping:
        for frame, center in enumerate(centers):
            absolute_center = start + center
            if segment.start <= absolute_center < segment.end:
                active[frame].add(speaker_index[segment.speaker_id])

    class_indices: list[int] = []
    ignored_frames: list[int] = []
    overlap_histogram: Counter[str] = Counter()
    for frame, speakers in enumerate(active):
        overlap_histogram[str(len(speakers))] += 1
        if len(speakers) > MAXIMUM_OVERLAP:
            ignored_frames.append(frame)
            class_indices.append(0)
        elif not speakers:
            class_indices.append(0)
        elif len(speakers) == 1:
            class_indices.append(1 + next(iter(speakers)))
        else:
            left, right = sorted(speakers)
            preceding_pairs = left * (2 * SPEAKER_CAPACITY - left - 1) // 2
            within_left = right - left - 1
            class_indices.append(1 + SPEAKER_CAPACITY + preceding_pairs + within_left)

    row: dict[str, object] = {
        "schemaVersion": 1,
        "recordingId": record.recording_id,
        "language": record.language,
        "split": record.split,
        "audioPath": str(record.audio_path),
        "offsetSeconds": start,
        "durationSeconds": end - start,
        "frameRateHz": FRAME_RATE_HZ,
        "frameCenterOffsetSeconds": centers[0],
        "frameStepSeconds": centers[1] - centers[0] if len(centers) > 1 else 0.02,
        "frameCount": frame_count,
        "globalSpeakerIds": [
            f"{record.speaker_namespace}/{speaker_id}" for speaker_id in speaker_ids
        ],
        "localSpeakerCount": len(speaker_ids),
        "powersetClassIndices": class_indices,
        "ignoredFrameIndices": ignored_frames,
    }
    return row, overlap_histogram


def curriculum_rows(record: prepare_corpus.Recording) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for length in CURRICULUM_SECONDS:
        if record.duration_seconds + 1e-6 < length:
            continue
        hop = length / 2
        for start in window_starts(record.duration_seconds, length, hop):
            end = start + length
            speakers = sorted(
                {
                    segment.speaker_id
                    for segment in record.rttm_segments
                    if segment.start < end and segment.end > start
                }
            )
            if not speakers:
                continue
            if len(speakers) > SPEAKER_CAPACITY:
                raise PreparationError(
                    f"{record.recording_id}@{start:.3f}/{length}: speaker capacity exceeded"
                )
            rows.append(
                {
                    "schemaVersion": 1,
                    "recordingId": record.recording_id,
                    "language": record.language,
                    "split": record.split,
                    "audioPath": str(record.audio_path),
                    "rttmPath": str(record.rttm_path),
                    "offsetSeconds": start,
                    "durationSeconds": float(length),
                    "curriculumSeconds": length,
                    "globalSpeakerIds": [
                        f"{record.speaker_namespace}/{speaker_id}" for speaker_id in speakers
                    ],
                }
            )
    return rows


def write_new_directory(output: Path, files: dict[str, bytes]) -> None:
    if output.exists():
        raise PreparationError(f"output already exists: {output}")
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


def prepare(corpus: Path, output: Path, scope: str) -> dict[str, object]:
    scopes = {
        "development-only": frozenset({"train", "development"}),
        "full": frozenset({"train", "development", "holdout"}),
    }
    if scope not in scopes:
        raise PreparationError(f"unknown scope: {scope}")
    records = prepare_corpus.load_corpus(corpus.resolve(), scopes[scope])
    local_rows: dict[str, list[dict[str, object]]] = {
        split: [] for split in scopes[scope]
    }
    global_rows: dict[str, list[dict[str, object]]] = {
        split: [] for split in scopes[scope]
    }
    overlap_histogram: Counter[str] = Counter()
    local_speaker_histogram: Counter[str] = Counter()
    ignored_frame_count = 0
    for record in records:
        for start in window_starts(
            record.duration_seconds, LOCAL_WINDOW_SECONDS, LOCAL_HOP_SECONDS
        ):
            row, histogram = local_window_row(record, start)
            local_rows[record.split].append(row)
            overlap_histogram.update(histogram)
            local_speaker_histogram[str(row["localSpeakerCount"])] += 1
            ignored_frame_count += len(row["ignoredFrameIndices"])
        global_rows[record.split].extend(curriculum_rows(record))

    files: dict[str, bytes] = {}
    for split, rows in local_rows.items():
        files[f"local_{split}_windows.jsonl"] = encode_jsonl(rows)
    for split, rows in global_rows.items():
        files[f"global_{split}_curriculum.jsonl"] = encode_jsonl(rows)
    inventory = [
        {
            "recordingId": record.recording_id,
            "language": record.language,
            "split": record.split,
            "durationSeconds": record.duration_seconds,
            "speakerCount": len(record.speaker_ids),
            "audioSHA256": record.audio_sha256,
            "rttmSHA256": record.rttm_sha256,
        }
        for record in records
    ]
    audit = {
        "schemaVersion": 1,
        "scope": scope,
        "architectureId": "mask_global_memory_eend_vc_v1",
        "localWindowSeconds": LOCAL_WINDOW_SECONDS,
        "localHopSeconds": LOCAL_HOP_SECONDS,
        "frameRateHz": FRAME_RATE_HZ,
        "speakerCapacity": SPEAKER_CAPACITY,
        "maximumRepresentedOverlap": MAXIMUM_OVERLAP,
        "localWindowCountBySplit": {
            split: len(rows) for split, rows in sorted(local_rows.items())
        },
        "curriculumSegmentCountBySplit": {
            split: len(rows) for split, rows in sorted(global_rows.items())
        },
        "localSpeakerCountHistogram": dict(sorted(local_speaker_histogram.items())),
        "referenceOverlapCardinalityFrameHistogram": dict(sorted(overlap_histogram.items())),
        "ignoredMoreThanTwoSpeakerFrameCount": ignored_frame_count,
        "records": inventory,
    }
    files["DATA_AUDIT.json"] = canonical_json(audit)
    freeze = {
        "schemaVersion": 1,
        "scope": scope,
        "includedSplits": sorted(scopes[scope]),
        "containsHoldout": "holdout" in scopes[scope],
        "architectureId": "mask_global_memory_eend_vc_v1",
        "files": {
            relative: {"sha256": sha256_bytes(content), "bytes": len(content)}
            for relative, content in sorted(files.items())
        },
    }
    files["FREEZE.json"] = canonical_json(freeze)
    write_new_directory(output.resolve(), files)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scope", choices=("development-only", "full"), default="development-only"
    )
    arguments = parser.parse_args()
    result = prepare(arguments.corpus, arguments.output, arguments.scope)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (PreparationError, prepare_corpus.CorpusError, OSError) as error:
        raise SystemExit(str(error)) from error
