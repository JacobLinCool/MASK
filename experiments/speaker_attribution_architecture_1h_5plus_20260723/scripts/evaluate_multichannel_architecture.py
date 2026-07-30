#!/usr/bin/env python3
"""Evaluate deterministic, reference-free multi-microphone attribution fusion.

The prediction half receives only aligned model traces. Reference turns are exposed only
to the scoring half, after every candidate prediction has been materialized in memory.
No candidate contains a tunable similarity threshold or uses a scored channel ranking.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from diagnose_attribution import best_injective_mapping, rasterize, score_view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, action="append", required=True)
    parser.add_argument("--frame-step", type=float, default=0.01)
    parser.add_argument("--collar", type=float, default=0.25)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def stable_vote(values: list[str]) -> str:
    counts = Counter(values)
    maximum = max(counts.values())
    tied = {value for value, count in counts.items() if count == maximum}
    return next(value for value in values if value in tied)


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, np.finfo(np.float64).eps)


def spherical_kmeans(
    features: np.ndarray,
    speaker_count: int,
    durations: np.ndarray,
    valid: np.ndarray,
    initialization: str,
    fallback_identities: list[str],
) -> list[str]:
    """Deterministic exact-rank clustering independent of MOSS identity assignments."""
    unit = unit_rows(features[valid])
    valid_indexes = np.flatnonzero(valid)
    valid_durations = durations[valid]
    if initialization == "longest_farthest":
        first = int(np.argmax(valid_durations))
    elif initialization == "medoid_farthest":
        first = int(np.argmax(unit @ unit.T @ valid_durations))
    else:
        raise ValueError(f"unknown initialization {initialization}")
    seeds = [first]
    while len(seeds) < speaker_count:
        similarity_to_seed = np.max(unit @ unit[seeds].T, axis=1)
        similarity_to_seed[seeds] = np.inf
        seeds.append(int(np.argmin(similarity_to_seed)))
    centroids = unit[seeds]
    assignments = np.full(len(unit), -1, dtype=np.int64)
    for _ in range(100):
        updated = np.argmax(unit @ centroids.T, axis=1)
        if np.array_equal(updated, assignments):
            break
        assignments = updated
        next_centroids = []
        for cluster in range(speaker_count):
            members = assignments == cluster
            if not np.any(members):
                raise ValueError("exact-rank clustering produced an empty identity")
            next_centroids.append(
                np.average(unit[members], axis=0, weights=valid_durations[members])
            )
        centroids = unit_rows(np.stack(next_centroids))
    result = ["UNASSIGNED"] * len(features)
    for offset, index in enumerate(valid_indexes):
        result[index] = f"K{int(assignments[offset]) + 1:02d}"
    source_labels = sorted(set(fallback_identities))
    cluster_labels = [f"K{cluster + 1:02d}" for cluster in range(speaker_count)]
    weights = [[0.0 for _ in cluster_labels] for _ in source_labels]
    for index in valid_indexes:
        weights[source_labels.index(fallback_identities[index])][
            cluster_labels.index(result[index])
        ] += float(durations[index])
    identity_to_cluster = {
        source_labels[source]: cluster_labels[cluster]
        for source, cluster in best_injective_mapping(weights).items()
    }
    for index in np.flatnonzero(~valid):
        result[index] = identity_to_cluster[fallback_identities[index]]
    return result


def aligned_traces(raws: list[dict[str, object]]) -> None:
    if len(raws) < 2:
        raise ValueError("multi-microphone evaluation requires at least two traces")
    first_turns = raws[0]["hypothesisTurns"]
    first_evidence = raws[0]["attributionEvidence"]
    first_reference = raws[0]["referenceSegments"]
    for channel, raw in enumerate(raws):
        if raw.get("status") != "succeeded":
            raise ValueError(f"channel {channel} did not succeed")
        if raw["referenceSegments"] != first_reference:
            raise ValueError(f"channel {channel} has a different reference trace")
        turns = raw["hypothesisTurns"]
        evidence = raw["attributionEvidence"]
        if len(turns) != len(first_turns) or len(evidence) != len(first_evidence):
            raise ValueError(f"channel {channel} has a different segment count")
        for index, (turn, baseline, item, baseline_item) in enumerate(
            zip(turns, first_turns, evidence, first_evidence, strict=True)
        ):
            if (turn["start"], turn["end"]) != (baseline["start"], baseline["end"]):
                raise ValueError(f"channel {channel} segment {index} is not time-aligned")
            if item["segmentId"] != baseline_item["segmentId"]:
                raise ValueError(f"channel {channel} segment {index} has a different ID")


def cross_channel_identity_maps(
    turns_by_channel: list[list[dict[str, object]]], durations: np.ndarray
) -> list[dict[str, str]]:
    """Register anonymous per-channel IDs to channel zero using aligned observations."""
    anchor_labels = sorted({turn["speakerId"] for turn in turns_by_channel[0]})
    anchor_index = {label: index for index, label in enumerate(anchor_labels)}
    mappings: list[dict[str, str]] = []
    for turns in turns_by_channel:
        source_labels = sorted({turn["speakerId"] for turn in turns})
        source_index = {label: index for index, label in enumerate(source_labels)}
        weights = [[0.0 for _ in anchor_labels] for _ in source_labels]
        for index, turn in enumerate(turns):
            source = source_index[turn["speakerId"]]
            anchor = anchor_index[turns_by_channel[0][index]["speakerId"]]
            weights[source][anchor] += float(durations[index])
        assignment = best_injective_mapping(weights)
        if len(assignment) != len(source_labels):
            raise ValueError("could not register every channel identity")
        mappings.append(
            {
                source_labels[source]: anchor_labels[anchor]
                for source, anchor in assignment.items()
            }
        )
    return mappings


def build_predictions(raws: list[dict[str, object]]) -> dict[str, list[str]]:
    """Build predictions without reference labels or scored outcomes."""
    aligned_traces(raws)
    turns_by_channel = [raw["hypothesisTurns"] for raw in raws]
    evidence_by_channel = [raw["attributionEvidence"] for raw in raws]
    sample_count = len(turns_by_channel[0])
    labels = sorted({turn["speakerId"] for turn in turns_by_channel[0]})
    durations = np.array(
        [float(turn["end"]) - float(turn["start"]) for turn in turns_by_channel[0]]
    )
    identity_maps = cross_channel_identity_maps(turns_by_channel, durations)

    final_views = [
        [identity_maps[channel][turn["speakerId"]] for turn in turns]
        for channel, turns in enumerate(turns_by_channel)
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
    acoustic_views = [
        [
            identity_maps[channel][
                item.get("acousticSpeakerId", turns_by_channel[channel][index]["speakerId"])
            ]
            for index, item in enumerate(evidence)
        ]
        for channel, evidence in enumerate(evidence_by_channel)
    ]

    predictions: dict[str, list[str]] = {
        "multichannel_final_plurality": [
            stable_vote([view[index] for view in final_views])
            for index in range(sample_count)
        ],
        "multichannel_acoustic_plurality": [
            stable_vote([view[index] for view in acoustic_views])
            for index in range(sample_count)
        ],
        "multichannel_all_discrete_views_plurality": [
            stable_vote(
                [view[index] for view in local_views]
                + [view[index] for view in fluid_views]
                + [view[index] for view in acoustic_views]
            )
            for index in range(sample_count)
        ],
    }
    valid = np.array(
        [
            all(item.get("embedding") is not None for item in channel_evidence)
            for channel_evidence in zip(*evidence_by_channel, strict=True)
        ],
        dtype=bool,
    )

    # Identity scores are cosine similarities computed independently in each channel's
    # embedding space. Equal-weight score pooling is invariant to microphone order and
    # cannot select a channel using development accuracy.
    inverse_identity_maps = [
        {anchor: source for source, anchor in mapping.items()}
        for mapping in identity_maps
    ]
    score_tensor = np.array(
        [
            [
                [
                    float(
                        item["acousticSimilarityBySpeaker"][
                            inverse_identity_maps[channel][label]
                        ]
                    )
                    for label in labels
                ]
                for item in evidence
            ]
            for channel, evidence in enumerate(evidence_by_channel)
        ],
        dtype=np.float64,
    )
    mean_scores = score_tensor.mean(axis=0)
    median_scores = np.median(score_tensor, axis=0)
    predictions["multichannel_mean_identity_score"] = [
        labels[int(index)] if valid[row]
        else predictions["multichannel_final_plurality"][row]
        for row, index in enumerate(np.argmax(mean_scores, axis=1))
    ]
    predictions["multichannel_median_identity_score"] = [
        labels[int(index)] if valid[row]
        else predictions["multichannel_final_plurality"][row]
        for row, index in enumerate(np.argmax(median_scores, axis=1))
    ]

    # Mixture-of-microphones routing: for each segment, choose the view with the largest
    # top-one versus top-two identity margin. This is a rank rule, not a calibrated gate.
    sorted_scores = np.sort(score_tensor, axis=2)
    margins = sorted_scores[:, :, -1] - sorted_scores[:, :, -2]
    routed_channels = np.argmax(margins, axis=0)
    predictions["multichannel_max_margin_router"] = [
        acoustic_views[int(routed_channels[index])][index]
        if valid[index] else predictions["multichannel_final_plurality"][index]
        for index in range(sample_count)
    ]

    # Pooled spatial representation: concatenate unit embeddings from every synchronized
    # microphone, then learn one duration-weighted prototype per MOSS-aligned identity.
    embedding_tensor = np.array(
        [
            [
                np.asarray(item.get("embedding", np.zeros(256)), dtype=np.float64)
                for item in evidence
            ]
            for evidence in evidence_by_channel
        ]
    )
    unit_embeddings = np.stack(
        [unit_rows(embedding_tensor[channel]) for channel in range(len(raws))]
    )
    concatenated = unit_rows(
        np.concatenate([unit_embeddings[channel] for channel in range(len(raws))], axis=1)
    )
    for initialization in ("longest_farthest", "medoid_farthest"):
        clustered = spherical_kmeans(
            concatenated,
            len(labels),
            durations,
            valid,
            initialization,
            predictions["multichannel_final_plurality"],
        )
        predictions[f"multichannel_exact_rank_spherical_kmeans_{initialization}"] = [
            clustered[index] if valid[index]
            else predictions["multichannel_final_plurality"][index]
            for index in range(sample_count)
        ]
        for channel in range(len(raws)):
            channel_clustered = spherical_kmeans(
                unit_embeddings[channel],
                len(labels),
                durations,
                valid,
                initialization,
                predictions["multichannel_final_plurality"],
            )
            predictions[
                f"channel_{channel}_exact_rank_spherical_kmeans_{initialization}"
            ] = [
                channel_clustered[index] if valid[index]
                else predictions["multichannel_final_plurality"][index]
                for index in range(sample_count)
            ]
    local_consensus = [
        stable_vote([view[index] for view in local_views])
        for index in range(sample_count)
    ]
    prototypes = []
    for label in labels:
        members = np.array([value == label for value in local_consensus])
        if not np.any(members):
            raise ValueError(f"identity {label} has no prototype members")
        prototypes.append(np.average(concatenated[members], axis=0, weights=durations[members]))
    prototype_matrix = unit_rows(np.stack(prototypes))
    spatial_scores = concatenated @ prototype_matrix.T
    predictions["multichannel_concatenated_embedding"] = [
        labels[int(index)] if valid[row]
        else predictions["multichannel_final_plurality"][row]
        for row, index in enumerate(np.argmax(spatial_scores, axis=1))
    ]
    predictions["multichannel_spatial_with_discrete_consensus"] = [
        stable_vote(
            [
                predictions["multichannel_concatenated_embedding"][index],
                predictions["multichannel_final_plurality"][index],
                predictions["multichannel_acoustic_plurality"][index],
            ]
        )
        for index in range(sample_count)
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
    predictions = build_predictions(raws)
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
