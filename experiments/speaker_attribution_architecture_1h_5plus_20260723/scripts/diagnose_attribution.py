#!/usr/bin/env python3
"""Read-only, deterministic attribution diagnostics for development runs.

This script is deliberately outside the inference path.  It may read reference
RTTM evidence only after a raw run has completed, and it never emits parameters
consumed by the production solver.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--comparison-raw", type=Path)
    parser.add_argument("--frame-step", type=float, default=0.01)
    parser.add_argument("--collar", type=float, default=0.25)
    return parser.parse_args()


def rasterize(
    segments: list[tuple[str, float, float]],
    labels: list[str],
    frame_count: int,
    frame_step: float,
) -> list[int]:
    indexes = {label: index for index, label in enumerate(labels)}
    masks = [0] * frame_count
    for label, start, end in segments:
        first = max(0, int(-(-(start / frame_step - 0.5) // 1)))
        stop = min(frame_count, int(-(-(end / frame_step - 0.5) // 1)))
        bit = 1 << indexes[label]
        for frame in range(first, stop):
            masks[frame] |= bit
    return masks


def nearest_fill(masks: list[int]) -> list[int]:
    result = [mask.bit_length() - 1 if mask else -1 for mask in masks]
    before = [(-1, 10**9)] * len(result)
    speaker = -1
    at = -1
    for frame, value in enumerate(result):
        if value >= 0:
            speaker, at = value, frame
        elif speaker >= 0:
            before[frame] = (speaker, frame - at)
    speaker = -1
    at = len(result)
    for frame in range(len(result) - 1, -1, -1):
        if result[frame] >= 0:
            speaker, at = result[frame], frame
            continue
        prior, prior_distance = before[frame]
        next_distance = at - frame if speaker >= 0 else 10**9
        if prior_distance < next_distance:
            result[frame] = prior
        elif next_distance < prior_distance:
            result[frame] = speaker
        else:
            choices = [value for value in (prior, speaker) if value >= 0]
            result[frame] = min(choices) if choices else -1
    return result


def best_injective_mapping(weights: list[list[int]]) -> dict[int, int]:
    """Exact row-to-distinct-column assignment; extra rows remain unmapped."""
    if not weights:
        return {}
    rows = len(weights)
    columns = len(weights[0])
    best_score = -1
    best: dict[int, int] = {}
    if rows <= columns:
        for chosen_columns in itertools.permutations(range(columns), rows):
            score = sum(weights[row][column] for row, column in enumerate(chosen_columns))
            if score > best_score:
                best_score = score
                best = dict(enumerate(chosen_columns))
    else:
        for chosen_rows in itertools.combinations(range(rows), columns):
            for chosen_columns in itertools.permutations(range(columns)):
                score = sum(
                    weights[row][column]
                    for row, column in zip(chosen_rows, chosen_columns, strict=True)
                )
                if score > best_score:
                    best_score = score
                    best = dict(zip(chosen_rows, chosen_columns, strict=True))
    return best


def score_view(
    name: str,
    view_segments: list[tuple[str, float, float]],
    reference_masks: list[int],
    reference_labels: list[str],
    scorable: list[bool],
    frame_step: float,
    frame_range: range,
) -> dict[str, object]:
    view_labels = sorted({label for label, _, _ in view_segments})
    masks = rasterize(view_segments, view_labels, len(reference_masks), frame_step)
    filled = nearest_fill(masks)
    weights = [[0 for _ in reference_labels] for _ in view_labels]
    total = 0
    for frame in frame_range:
        if not scorable[frame] or reference_masks[frame].bit_count() != 1:
            continue
        total += 1
        hypothesis = filled[frame]
        if hypothesis >= 0:
            reference = reference_masks[frame].bit_length() - 1
            weights[hypothesis][reference] += 1
    injective = best_injective_mapping(weights)
    injective_correct = sum(weights[row][column] for row, column in injective.items())
    many_to_one = {
        row: max(range(len(reference_labels)), key=lambda column: (weights[row][column], -column))
        for row in range(len(view_labels))
    }
    many_correct = sum(weights[row][column] for row, column in many_to_one.items())
    return {
        "view": name,
        "hypothesis_labels": view_labels,
        "scored_seconds": total * frame_step,
        "injective_accuracy": injective_correct / total if total else 0,
        "injective_mapping": {
            view_labels[row]: reference_labels[column] for row, column in injective.items()
        },
        "many_to_one_accuracy": many_correct / total if total else 0,
        "many_to_one_mapping": {
            view_labels[row]: reference_labels[column] for row, column in many_to_one.items()
        },
        "confusion_seconds": {
            view_labels[row]: {
                reference_labels[column]: value * frame_step
                for column, value in enumerate(row_weights)
                if value
            }
            for row, row_weights in enumerate(weights)
        },
    }


def main() -> None:
    args = parse_args()
    transcript = json.loads(args.transcript.read_text())
    raw = json.loads(args.raw.read_text())
    duration = float(raw["limitSeconds"])
    frame_count = int(duration // args.frame_step)

    references = [
        (segment["speakerId"], float(segment["start"]), float(segment["end"]))
        for segment in raw["referenceSegments"]
    ]
    reference_labels = sorted({label for label, _, _ in references})
    reference_masks = rasterize(references, reference_labels, frame_count, args.frame_step)
    scorable = [True] * frame_count
    half = args.collar / 2
    for _, start, end in references:
        for boundary in (start, end):
            first = max(0, int((boundary - half) // args.frame_step))
            stop = min(frame_count, int(-(-(boundary + half) // args.frame_step)))
            for frame in range(first, stop):
                scorable[frame] = False

    attribution = [
        (turn["speakerId"], float(turn["start"]), float(turn["end"]))
        for turn in raw["hypothesisTurns"]
    ]
    local_by_chunk: dict[int, list[tuple[str, float, float]]] = defaultdict(list)
    chunk_bounds: dict[int, tuple[float, float]] = {}
    for segment in transcript["segments"]:
        chunk = int(segment["chunkIndex"])
        local_by_chunk[chunk].append(
            (segment["speakerLabel"], float(segment["start"]), float(segment["end"]))
        )
        current = chunk_bounds.get(chunk, (duration, 0.0))
        chunk_bounds[chunk] = (
            min(current[0], float(segment["start"])),
            max(current[1], float(segment["end"])),
        )

    results = [
        score_view(
            "final_global",
            attribution,
            reference_masks,
            reference_labels,
            scorable,
            args.frame_step,
            range(frame_count),
        )
    ]
    for chunk in sorted(local_by_chunk):
        start, end = chunk_bounds[chunk]
        frames = range(
            max(0, int(start // args.frame_step)),
            min(frame_count, int(-(-(end / args.frame_step) // 1))),
        )
        results.append(
            score_view(
                f"moss_local_chunk_{chunk}",
                local_by_chunk[chunk],
                reference_masks,
                reference_labels,
                scorable,
                args.frame_step,
                frames,
            )
        )
        results.append(
            score_view(
                f"final_chunk_{chunk}",
                attribution,
                reference_masks,
                reference_labels,
                scorable,
                args.frame_step,
                frames,
            )
        )

    output: dict[str, object] = {"views": results}
    if args.comparison_raw:
        comparison = json.loads(args.comparison_raw.read_text())
        comparison_turns = [
            (turn["speakerId"], float(turn["start"]), float(turn["end"]))
            for turn in comparison["hypothesisTurns"]
        ]
        primary_labels = sorted({label for label, _, _ in attribution})
        comparison_labels = sorted({label for label, _, _ in comparison_turns})
        if primary_labels != comparison_labels:
            raise ValueError("comparison hypothesis label spaces differ")
        primary_filled = nearest_fill(
            rasterize(attribution, primary_labels, frame_count, args.frame_step)
        )
        comparison_filled = nearest_fill(
            rasterize(comparison_turns, comparison_labels, frame_count, args.frame_step)
        )
        mapping = results[0]["injective_mapping"]
        counters = defaultdict(int)
        by_chunk: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        chunk_by_frame = [-1] * frame_count
        for chunk, (start, end) in chunk_bounds.items():
            first = max(0, int(start // args.frame_step))
            stop = min(frame_count, int(-(-(end / args.frame_step) // 1)))
            for frame in range(first, stop):
                chunk_by_frame[frame] = chunk
        for frame in range(frame_count):
            if not scorable[frame] or reference_masks[frame].bit_count() != 1:
                continue
            reference = reference_labels[reference_masks[frame].bit_length() - 1]
            primary = primary_labels[primary_filled[frame]] if primary_filled[frame] >= 0 else None
            other = comparison_labels[comparison_filled[frame]] if comparison_filled[frame] >= 0 else None
            primary_correct = primary is not None and mapping.get(primary) == reference
            other_correct = other is not None and mapping.get(other) == reference
            if primary == other:
                key = "agree_correct" if primary_correct else "agree_wrong"
            elif primary_correct and not other_correct:
                key = "primary_only_correct"
            elif other_correct and not primary_correct:
                key = "comparison_only_correct"
            else:
                key = "disagree_both_wrong"
            counters[key] += 1
            by_chunk[chunk_by_frame[frame]][key] += 1
        transcript_segments = transcript["segments"]
        if len(transcript_segments) != len(attribution) or len(attribution) != len(comparison_turns):
            raise ValueError("comparison requires one hypothesis turn per MOSS segment")
        tracklet_votes: dict[tuple[int, str], dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for segment, (speaker, start, end) in zip(transcript_segments, attribution, strict=True):
            key = (int(segment["chunkIndex"]), segment["speakerLabel"])
            tracklet_votes[key][speaker] += end - start
        aligned_local = {
            key: max(votes, key=lambda speaker: (votes[speaker], speaker))
            for key, votes in tracklet_votes.items()
        }
        disagreement: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        duration_bins = ((0, 1), (1, 2), (2, 4), (4, 8), (8, float("inf")))
        for index, (segment, primary_turn, other_turn) in enumerate(
            zip(transcript_segments, attribution, comparison_turns, strict=True)
        ):
            primary_speaker, start, end = primary_turn
            other_speaker, _, _ = other_turn
            if primary_speaker == other_speaker:
                continue
            local = aligned_local[(int(segment["chunkIndex"]), segment["speakerLabel"])]
            relation = (
                "primary_is_local" if primary_speaker == local and other_speaker != local
                else "comparison_is_local" if other_speaker == local and primary_speaker != local
                else "neither_is_local"
            )
            duration = end - start
            bin_name = next(
                f"{lower:g}-{upper:g}" for lower, upper in duration_bins
                if lower <= duration < upper
            )
            first = max(0, int(start // args.frame_step))
            stop = min(frame_count, int(-(-(end / args.frame_step) // 1)))
            for frame in range(first, stop):
                if not scorable[frame] or reference_masks[frame].bit_count() != 1:
                    continue
                reference = reference_labels[reference_masks[frame].bit_length() - 1]
                primary_correct = mapping.get(primary_speaker) == reference
                other_correct = mapping.get(other_speaker) == reference
                result_key = (
                    "primary_only_correct" if primary_correct and not other_correct
                    else "comparison_only_correct" if other_correct and not primary_correct
                    else "both_wrong"
                )
                disagreement[f"relation:{relation}"][result_key] += args.frame_step
                disagreement[f"duration:{bin_name}"][result_key] += args.frame_step
                disagreement[f"chunk:{int(segment['chunkIndex'])}"][result_key] += args.frame_step
        output["comparison"] = {
            "primary": args.raw.name,
            "comparison": args.comparison_raw.name,
            "seconds": {key: value * args.frame_step for key, value in counters.items()},
            "by_chunk_seconds": {
                str(chunk): {key: value * args.frame_step for key, value in values.items()}
                for chunk, values in by_chunk.items()
            },
            "disagreement_segment_breakdown_seconds": disagreement,
        }
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
