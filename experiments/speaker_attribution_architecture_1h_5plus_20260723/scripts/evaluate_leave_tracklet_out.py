#!/usr/bin/env python3
"""Evaluate leave-one-MOSS-tracklet-out multi-view identity attribution."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from diagnose_attribution import rasterize, score_view
from evaluate_multichannel_architecture import (
    cross_channel_identity_maps,
    stable_vote,
    unit_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, action="append", required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frame-step", type=float, default=0.01)
    parser.add_argument("--collar", type=float, default=0.25)
    return parser.parse_args()


def build_predictions(
    raws: list[dict[str, object]], transcript: dict[str, object]
) -> dict[str, list[str]]:
    """Reference-free predictor boundary; no RTTM-derived value may enter here."""
    turns_by_channel = [raw["hypothesisTurns"] for raw in raws]
    evidence_by_channel = [raw["attributionEvidence"] for raw in raws]
    turns = turns_by_channel[0]
    segments = transcript["segments"]
    if len(segments) != len(turns):
        raise ValueError("transcript and evidence are not aligned")
    durations = np.array([float(turn["end"]) - float(turn["start"]) for turn in turns])
    identity_maps = cross_channel_identity_maps(turns_by_channel, durations)
    labels = sorted({turn["speakerId"] for turn in turns})
    final_views = [
        [identity_maps[channel][turn["speakerId"]] for turn in channel_turns]
        for channel, channel_turns in enumerate(turns_by_channel)
    ]
    local_views = [
        [
            identity_maps[channel][
                item.get("localSpeakerId", turns_by_channel[channel][index]["speakerId"])
            ]
            for index, item in enumerate(evidence)
        ]
        for channel, evidence in enumerate(evidence_by_channel)
    ]
    fluid_views = [
        [identity_maps[channel][item["fluidSpeakerId"]] for item in evidence]
        for channel, evidence in enumerate(evidence_by_channel)
    ]
    final = [stable_vote([view[index] for view in final_views]) for index in range(len(turns))]
    local = [stable_vote([view[index] for view in local_views]) for index in range(len(turns))]
    fluid = [stable_vote([view[index] for view in fluid_views]) for index in range(len(turns))]
    all_discrete = [
        stable_vote(
            [view[index] for view in final_views]
            + [view[index] for view in local_views]
            + [view[index] for view in fluid_views]
        )
        for index in range(len(turns))
    ]
    valid = np.array(
        [
            all(item.get("embedding") is not None for item in channel_items)
            for channel_items in zip(*evidence_by_channel, strict=True)
        ]
    )
    unit_embeddings = np.stack(
        [
            unit_rows(
                np.stack(
                    [
                        np.asarray(item.get("embedding", np.zeros(256)), dtype=np.float64)
                        for item in evidence
                    ]
                )
            )
            for evidence in evidence_by_channel
        ]
    )
    tracklet_keys = [
        (int(segment["chunkIndex"]), segment["speakerLabel"])
        for segment in segments
    ]
    predictions: dict[str, list[str]] = {
        "multichannel_final_plurality": final,
        "multichannel_all_discrete_plurality": all_discrete,
    }
    for seed_name, seed_labels in (
        ("final", final),
        ("local", local),
        ("all_discrete", all_discrete),
    ):
        predicted = list(seed_labels)
        for tracklet in sorted(set(tracklet_keys)):
            targets = [index for index, key in enumerate(tracklet_keys) if key == tracklet]
            training = np.array(
                [valid[index] and tracklet_keys[index] != tracklet for index in range(len(turns))]
            )
            channel_prototypes = []
            for channel in range(len(raws)):
                prototypes = []
                for label in labels:
                    members = training & np.array([value == label for value in seed_labels])
                    if not np.any(members):
                        raise ValueError(f"no independent anchor for {tracklet} / {label}")
                    prototypes.append(
                        np.average(
                            unit_embeddings[channel, members],
                            axis=0,
                            weights=durations[members],
                        )
                    )
                channel_prototypes.append(unit_rows(np.stack(prototypes)))
            for index in targets:
                if not valid[index]:
                    continue
                scores = np.mean(
                    [
                        unit_embeddings[channel, index] @ channel_prototypes[channel].T
                        for channel in range(len(raws))
                    ],
                    axis=0,
                )
                predicted[index] = labels[int(np.argmax(scores))]
        predictions[f"leave_tracklet_out_{seed_name}"] = predicted
        predictions[f"leave_tracklet_out_{seed_name}_with_local_fluid"] = [
            stable_vote([predicted[index], local[index], fluid[index]])
            for index in range(len(turns))
        ]
        predictions[f"leave_tracklet_out_{seed_name}_with_final"] = [
            stable_vote([predicted[index], final[index], predicted[index]])
            for index in range(len(turns))
        ]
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
        result = score_view(
            name,
            [
                (identities[index], float(turn["start"]), float(turn["end"]))
                for index, turn in enumerate(turns)
            ],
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
