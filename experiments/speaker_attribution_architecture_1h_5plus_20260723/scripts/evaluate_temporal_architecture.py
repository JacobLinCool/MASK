#!/usr/bin/env python3
"""Evaluate reference-free temporal identity models on aligned speaker evidence."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from diagnose_attribution import rasterize, score_view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, action="append", required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frame-step", type=float, default=0.01)
    parser.add_argument("--collar", type=float, default=0.25)
    return parser.parse_args()


def stable_vote(values: list[str]) -> str:
    counts = Counter(values)
    maximum = max(counts.values())
    tied = {value for value, count in counts.items() if count == maximum}
    return next(value for value in values if value in tied)


def duration_mode(values: list[str], indexes: list[int], durations: np.ndarray) -> str:
    totals: dict[str, float] = defaultdict(float)
    for index in indexes:
        totals[values[index]] += float(durations[index])
    maximum = max(totals.values())
    tied = {label for label, total in totals.items() if total == maximum}
    return next(values[index] for index in indexes if values[index] in tied)


def contiguous_groups(keys: list[object]) -> list[list[int]]:
    groups: list[list[int]] = []
    for index, key in enumerate(keys):
        if not groups or keys[groups[-1][-1]] != key:
            groups.append([index])
        else:
            groups[-1].append(index)
    return groups


def viterbi_latent_identity(
    views: list[list[str]], labels: list[str], chunk_indexes: np.ndarray
) -> list[str]:
    """Hard-EM HMM with learned transitions and annotator confusion matrices.

    Symmetric unit Dirichlet priors make all probabilities defined. There is no score
    threshold, transition penalty, or manually weighted evidence source.
    """
    label_index = {label: index for index, label in enumerate(labels)}
    observed = np.array(
        [[label_index[value] for value in view] for view in views], dtype=np.int64
    )
    hidden = np.array(
        [label_index[stable_vote([view[index] for view in views])] for index in range(len(views[0]))]
    )
    class_count = len(labels)
    for _ in range(100):
        prior_counts = np.ones(class_count, dtype=np.float64)
        for index in range(len(hidden)):
            if index == 0 or chunk_indexes[index] != chunk_indexes[index - 1]:
                prior_counts[hidden[index]] += 1
        initial = prior_counts / prior_counts.sum()

        transitions = np.ones((class_count, class_count), dtype=np.float64)
        for index in range(1, len(hidden)):
            if chunk_indexes[index] == chunk_indexes[index - 1]:
                transitions[hidden[index - 1], hidden[index]] += 1
        transitions /= transitions.sum(axis=1, keepdims=True)

        emissions = np.ones(
            (len(views), class_count, class_count), dtype=np.float64
        )
        for view in range(len(views)):
            for index, state in enumerate(hidden):
                emissions[view, state, observed[view, index]] += 1
            emissions[view] /= emissions[view].sum(axis=1, keepdims=True)

        updated = np.empty_like(hidden)
        for chunk in sorted(set(chunk_indexes.tolist())):
            indexes = np.flatnonzero(chunk_indexes == chunk)
            log_emission = np.zeros((len(indexes), class_count), dtype=np.float64)
            for offset, index in enumerate(indexes):
                for view in range(len(views)):
                    log_emission[offset] += np.log(
                        emissions[view, :, observed[view, index]]
                    )
            values = np.empty_like(log_emission)
            back = np.zeros((len(indexes), class_count), dtype=np.int64)
            values[0] = np.log(initial) + log_emission[0]
            for offset in range(1, len(indexes)):
                candidates = values[offset - 1][:, None] + np.log(transitions)
                back[offset] = np.argmax(candidates, axis=0)
                values[offset] = candidates[back[offset], np.arange(class_count)] + log_emission[offset]
            state = int(np.argmax(values[-1]))
            updated[indexes[-1]] = state
            for offset in range(len(indexes) - 1, 0, -1):
                state = int(back[offset, state])
                updated[indexes[offset - 1]] = state
        if np.array_equal(updated, hidden):
            break
        hidden = updated
    return [labels[index] for index in hidden]


def build_predictions(
    raws: list[dict[str, object]], transcript: dict[str, object]
) -> dict[str, list[str]]:
    """Reference-free predictor boundary. RTTM data must never enter this function."""
    turns_by_channel = [raw["hypothesisTurns"] for raw in raws]
    evidence_by_channel = [raw["attributionEvidence"] for raw in raws]
    turns = turns_by_channel[0]
    transcript_segments = transcript["segments"]
    if len(transcript_segments) != len(turns):
        raise ValueError("transcript and attribution segments differ")
    for channel, channel_turns in enumerate(turns_by_channel):
        if len(channel_turns) != len(turns) or any(
            (item["start"], item["end"]) != (base["start"], base["end"])
            for item, base in zip(channel_turns, turns, strict=True)
        ):
            raise ValueError(f"channel {channel} is not aligned")

    labels = sorted({turn["speakerId"] for turn in turns})
    durations = np.array([float(turn["end"]) - float(turn["start"]) for turn in turns])
    chunk_indexes = np.array([int(segment["chunkIndex"]) for segment in transcript_segments])
    final_views = [[turn["speakerId"] for turn in channel] for channel in turns_by_channel]
    local_views = [
        [
            item.get("localSpeakerId", turns_by_channel[channel][index]["speakerId"])
            for index, item in enumerate(evidence)
        ]
        for channel, evidence in enumerate(evidence_by_channel)
    ]
    fluid_views = [[item["fluidSpeakerId"] for item in evidence] for evidence in evidence_by_channel]
    acoustic_views = [
        [
            item.get("acousticSpeakerId", turns_by_channel[channel][index]["speakerId"])
            for index, item in enumerate(evidence)
        ]
        for channel, evidence in enumerate(evidence_by_channel)
    ]
    final = [stable_vote([view[index] for view in final_views]) for index in range(len(turns))]
    local = [stable_vote([view[index] for view in local_views]) for index in range(len(turns))]
    fluid = [stable_vote([view[index] for view in fluid_views]) for index in range(len(turns))]
    acoustic = [stable_vote([view[index] for view in acoustic_views]) for index in range(len(turns))]
    predictions: dict[str, list[str]] = {"multichannel_final_plurality": final}

    bridged = list(final)
    for index in range(1, len(turns) - 1):
        if (
            chunk_indexes[index - 1] == chunk_indexes[index] == chunk_indexes[index + 1]
            and final[index - 1] == final[index + 1]
        ):
            bridged[index] = final[index - 1]
    predictions["temporal_single_segment_bridge"] = bridged

    for key_name, keys in (
        (
            "moss_contiguous_tracklet",
            [(int(segment["chunkIndex"]), segment["speakerLabel"]) for segment in transcript_segments],
        ),
        (
            "fluid_contiguous_identity",
            [(int(chunk_indexes[index]), fluid[index]) for index in range(len(turns))],
        ),
        (
            "local_contiguous_identity",
            [(int(chunk_indexes[index]), local[index]) for index in range(len(turns))],
        ),
    ):
        grouped = list(final)
        for indexes in contiguous_groups(keys):
            identity = duration_mode(final, indexes, durations)
            for index in indexes:
                grouped[index] = identity
        predictions[key_name] = grouped

    observations = [final, local, fluid, acoustic]
    predictions["latent_identity_hmm_four_consensus_views"] = viterbi_latent_identity(
        observations, labels, chunk_indexes
    )
    predictions["latent_identity_hmm_all_channel_views"] = viterbi_latent_identity(
        final_views + local_views + fluid_views + acoustic_views,
        labels,
        chunk_indexes,
    )
    predictions["latent_identity_hmm_final_acoustic"] = viterbi_latent_identity(
        final_views + acoustic_views, labels, chunk_indexes
    )
    return predictions


def scoring_inputs(
    raw: dict[str, object], frame_step: float, collar: float
) -> tuple[list[int], list[str], list[bool], int]:
    duration = float(raw["limitSeconds"])
    frame_count = int(duration // frame_step)
    references = [
        (segment["speakerId"], float(segment["start"]), float(segment["end"]))
        for segment in raw["referenceSegments"]
    ]
    labels = sorted({label for label, _, _ in references})
    masks = rasterize(references, labels, frame_count, frame_step)
    scorable = [True] * frame_count
    half = collar / 2
    for _, start, end in references:
        for boundary in (start, end):
            first = max(0, int((boundary - half) // frame_step))
            stop = min(frame_count, math.ceil((boundary + half) / frame_step))
            for frame in range(first, stop):
                scorable[frame] = False
    return masks, labels, scorable, frame_count


def main() -> None:
    args = parse_args()
    raws = [json.loads(path.read_text()) for path in args.raw]
    transcript = json.loads(args.transcript.read_text())
    predictions = build_predictions(raws, transcript)
    reference_masks, reference_labels, scorable, frame_count = scoring_inputs(
        raws[0], args.frame_step, args.collar
    )
    turns = raws[0]["hypothesisTurns"]
    rows = []
    for name, identities in predictions.items():
        segments = [
            (identities[index], float(turn["start"]), float(turn["end"]))
            for index, turn in enumerate(turns)
        ]
        result = score_view(
            name,
            segments,
            reference_masks,
            reference_labels,
            scorable,
            args.frame_step,
            range(frame_count),
        )
        rows.append(
            {
                "model": name,
                "accuracy": result["injective_accuracy"],
                "mapping": result["injective_mapping"],
            }
        )
    rows.sort(key=lambda row: (-row["accuracy"], row["model"]))
    encoded = json.dumps(rows, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as handle:
            handle.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
