#!/usr/bin/env python3
"""Evaluate threshold-free structural attribution candidates on development evidence.

Every predictor consumes only the reference-free trace. RTTM is rasterized afterwards by
the scoring half of the script and is never passed into a predictor.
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
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--secondary-transcript", type=Path)
    parser.add_argument("--embedding-npz", type=Path)
    parser.add_argument("--frame-step", type=float, default=0.01)
    parser.add_argument("--collar", type=float, default=0.25)
    return parser.parse_args()


def stable_vote(values: list[str | None]) -> str:
    present = [value for value in values if value is not None]
    counts = Counter(present)
    maximum = max(counts.values())
    tied = {value for value, count in counts.items() if count == maximum}
    return next(value for value in present if value in tied)


def normalized(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float64).eps)


def classify_by_prototypes(
    vectors: np.ndarray,
    valid: np.ndarray,
    labels: list[str],
    prototypes: dict[str, np.ndarray],
    local: list[str | None],
) -> list[str]:
    ordered_labels = sorted(labels)
    matrix = normalized(np.stack([prototypes[label] for label in ordered_labels]))
    scores = normalized(vectors) @ matrix.T
    result: list[str] = []
    for index in range(len(vectors)):
        if valid[index]:
            result.append(ordered_labels[int(np.argmax(scores[index]))])
        else:
            result.append(local[index] or ordered_labels[0])
    return result


def dawid_skene(
    views: list[list[str | None]],
    labels: list[str],
    durations: np.ndarray,
) -> list[str]:
    """Deterministic, reference-free soft EM for aligned noisy identity views."""
    label_index = {label: index for index, label in enumerate(labels)}
    sample_count = len(views[0])
    class_count = len(labels)
    encoded = np.full((len(views), sample_count), -1, dtype=np.int64)
    for view_index, view in enumerate(views):
        for sample, value in enumerate(view):
            if value is not None:
                encoded[view_index, sample] = label_index[value]

    posterior = np.zeros((sample_count, class_count), dtype=np.float64)
    for sample in range(sample_count):
        present = encoded[:, sample]
        present = present[present >= 0]
        counts = np.bincount(present, minlength=class_count).astype(np.float64)
        posterior[sample] = counts / max(float(counts.sum()), 1.0)

    prior = np.full(class_count, 1 / class_count, dtype=np.float64)
    epsilon = np.finfo(np.float64).tiny
    prior_assignments: np.ndarray | None = None
    for _ in range(100):
        weighted_posterior = posterior * durations[:, None]
        prior = weighted_posterior.sum(axis=0)
        prior /= max(float(prior.sum()), epsilon)
        confusion = np.zeros(
            (len(views), class_count, class_count), dtype=np.float64
        )
        for view_index in range(len(views)):
            for observed in range(class_count):
                mask = encoded[view_index] == observed
                if np.any(mask):
                    confusion[view_index, :, observed] = weighted_posterior[mask].sum(axis=0)
            row_sums = confusion[view_index].sum(axis=1, keepdims=True)
            confusion[view_index] = np.divide(
                confusion[view_index],
                row_sums,
                out=np.full_like(confusion[view_index], 1 / class_count),
                where=row_sums > 0,
            )

        log_posterior = np.tile(np.log(np.maximum(prior, epsilon)), (sample_count, 1))
        for view_index in range(len(views)):
            for sample in range(sample_count):
                observed = encoded[view_index, sample]
                if observed >= 0:
                    log_posterior[sample] += np.log(
                        np.maximum(confusion[view_index, :, observed], epsilon)
                    )
        log_posterior -= log_posterior.max(axis=1, keepdims=True)
        posterior = np.exp(log_posterior)
        posterior /= posterior.sum(axis=1, keepdims=True)
        assignments = np.argmax(posterior, axis=1)
        if prior_assignments is not None and np.array_equal(assignments, prior_assignments):
            break
        prior_assignments = assignments
    return [labels[index] for index in np.argmax(posterior, axis=1)]


def build_predictions(
    raw: dict[str, object], transcript: dict[str, object],
    secondary_transcript: dict[str, object] | None,
) -> dict[str, list[str]]:
    """Reference-free predictors. Do not add RTTM or scored outcomes to this signature."""
    evidence = raw["attributionEvidence"]
    turns = raw["hypothesisTurns"]
    labels = sorted({turn["speakerId"] for turn in turns})
    speaker_count = len(labels)
    local = [item.get("localSpeakerId") for item in evidence]
    fluid = [item.get("fluidSpeakerId") for item in evidence]
    acoustic = [item.get("acousticSpeakerId") for item in evidence]
    valid = np.array(
        [item.get("embedding") is not None and local[index] is not None
         for index, item in enumerate(evidence)],
        dtype=bool,
    )
    dimensions = next(
        (len(item["embedding"]) for item in evidence if item.get("embedding") is not None),
        0,
    )
    if dimensions <= 0:
        raise ValueError("trace contains no valid embedding")
    vectors = np.zeros((len(evidence), dimensions), dtype=np.float64)
    for index, item in enumerate(evidence):
        if item.get("embedding") is not None:
            vectors[index] = item["embedding"]
    durations = np.array([turn["end"] - turn["start"] for turn in turns])
    transcript_segments = transcript["segments"]
    if len(transcript_segments) != len(evidence):
        raise ValueError("transcript/trace segment counts differ")

    predictions: dict[str, list[str]] = {
        "local_aligned": [value or labels[0] for value in local],
        "acoustic_original": [value or local[index] or labels[0] for index, value in enumerate(acoustic)],
        "three_view_majority": [
            stable_vote([acoustic[index], local[index], fluid[index]])
            for index in range(len(evidence))
        ],
    }

    similarities = normalized(vectors) @ normalized(vectors).T
    similarities[~valid, :] = -np.inf
    similarities[:, ~valid] = -np.inf
    np.fill_diagonal(similarities, -np.inf)
    neighbor_order = np.argsort(-similarities, axis=1, kind="stable")
    for neighbors_per_speaker, name in (
        (1, "knn_rank_1"),
        (speaker_count, "knn_rank_speaker_count"),
        (2 * speaker_count + 1, "knn_rank_twice_speaker_count_plus_one"),
    ):
        knn: list[str] = []
        for index in range(len(evidence)):
            if not valid[index]:
                knn.append(local[index] or labels[0])
                continue
            neighbor_labels = [
                local[neighbor]
                for neighbor in neighbor_order[index, :neighbors_per_speaker]
                if local[neighbor] is not None
            ]
            knn.append(
                stable_vote(neighbor_labels)
                if neighbor_labels else (local[index] or labels[0])
            )
        predictions[name] = knn
        predictions[f"{name}_with_local_fluid"] = [
            stable_vote([knn[index], local[index], fluid[index]])
            for index in range(len(evidence))
        ]

    prototype_sets: dict[str, dict[str, np.ndarray]] = {}
    for method in ("local_all", "agreement_core", "longest_half"):
        prototypes: dict[str, np.ndarray] = {}
        for label in labels:
            members = [
                index for index in range(len(evidence))
                if valid[index] and local[index] == label
            ]
            if method == "agreement_core":
                members = [index for index in members if acoustic[index] == label]
            elif method == "longest_half":
                members = sorted(members, key=lambda index: (-durations[index], index))[
                    : math.ceil(len(members) / 2)
                ]
            weights = durations[members]
            prototypes[label] = np.average(vectors[members], axis=0, weights=weights)
        prototype_sets[method] = prototypes

    for method, prototypes in prototype_sets.items():
        classified = classify_by_prototypes(vectors, valid, labels, prototypes, local)
        predictions[f"prototype_{method}"] = classified
        predictions[f"prototype_{method}_with_local_fluid"] = [
            stable_vote([classified[index], local[index], fluid[index]])
            for index in range(len(evidence))
        ]

    # Cross-chunk prototypes cannot use the segment's own MOSS tracklet to confirm its label.
    # They therefore provide a genuinely independent acoustic identity view without a score gate.
    chunk_indexes = np.array([int(segment["chunkIndex"]) for segment in transcript_segments])
    raw_tracklet_labels = [segment["speakerLabel"] for segment in transcript_segments]
    tracklet_keys = list(zip(chunk_indexes.tolist(), raw_tracklet_labels, strict=True))
    unique_tracklets = sorted({tracklet_keys[index] for index in np.flatnonzero(valid)})
    tracklet_prototypes: dict[tuple[int, str], np.ndarray] = {}
    tracklet_identities: dict[tuple[int, str], str] = {}
    for key in unique_tracklets:
        members = [
            index for index in range(len(evidence))
            if valid[index] and tracklet_keys[index] == key
        ]
        tracklet_prototypes[key] = np.average(
            vectors[members], axis=0, weights=durations[members]
        )
        member_identities = [local[index] for index in members if local[index] is not None]
        tracklet_identities[key] = (
            stable_vote(member_identities) if member_identities else labels[0]
        )

    normalized_tracklet_prototypes = {
        key: normalized(value[None, :])[0]
        for key, value in tracklet_prototypes.items()
    }
    cross_tracklet: list[str] = []
    cross_identity_centroid: list[str] = []
    unit_vectors = normalized(vectors)
    for index in range(len(evidence)):
        if not valid[index]:
            cross_tracklet.append(local[index] or labels[0])
            cross_identity_centroid.append(local[index] or labels[0])
            continue
        other_tracklets = [
            key for key in unique_tracklets if key[0] != chunk_indexes[index]
        ]
        selected_tracklet = max(
            other_tracklets,
            key=lambda key: (
                float(unit_vectors[index] @ normalized_tracklet_prototypes[key]),
                tuple(-ord(character) for character in tracklet_identities[key]),
            ),
        )
        cross_tracklet.append(tracklet_identities[selected_tracklet])

        other_indexes = np.flatnonzero(valid & (chunk_indexes != chunk_indexes[index]))
        other_prototypes = {
            label: np.average(
                vectors[[row for row in other_indexes if local[row] == label]],
                axis=0,
                weights=durations[[row for row in other_indexes if local[row] == label]],
            )
            for label in labels
        }
        cross_identity_centroid.append(
            classify_by_prototypes(
                vectors[index : index + 1],
                np.array([True]),
                labels,
                other_prototypes,
                [local[index]],
            )[0]
        )
    for name, predicted in (
        ("cross_chunk_tracklet", cross_tracklet),
        ("cross_chunk_identity_centroid", cross_identity_centroid),
    ):
        predictions[name] = predicted
        predictions[f"{name}_with_local_fluid"] = [
            stable_vote([predicted[index], local[index], fluid[index]])
            for index in range(len(evidence))
        ]

    predictions["latent_dawid_skene_primary_views"] = dawid_skene(
        [local, acoustic, fluid, cross_tracklet], labels, durations
    )
    predictions["latent_dawid_skene_identity_centroid"] = dawid_skene(
        [local, acoustic, fluid, cross_identity_centroid], labels, durations
    )

    # Recording-adapted LDA: local tracklets supply noisy class observations; the pooled
    # within-identity covariance learns the acoustic directions that are non-discriminative.
    # The classifier has equal class priors and no calibrated or hand-selected score gate.
    x = normalized(vectors[valid])
    y = np.array([labels.index(local[index]) for index in np.flatnonzero(valid)])
    means = np.stack([x[y == label_index].mean(axis=0) for label_index in range(speaker_count)])
    residuals = np.concatenate(
        [x[y == label_index] - means[label_index] for label_index in range(speaker_count)],
        axis=0,
    )
    covariance = residuals.T @ residuals / max(len(residuals) - speaker_count, 1)
    metrics = {
        "lda_pooled_full": np.linalg.pinv(covariance, hermitian=True),
        "lda_pooled_diagonal": np.diag(
            1 / np.maximum(np.diag(covariance), np.finfo(np.float64).eps)
        ),
    }
    for name, metric in metrics.items():
        classified: list[str] = []
        for index in range(len(evidence)):
            if not valid[index]:
                classified.append(local[index] or labels[0])
                continue
            differences = means - unit_vectors[index]
            distances = np.einsum("ki,ij,kj->k", differences, metric, differences)
            classified.append(labels[int(np.argmin(distances))])
        predictions[name] = classified
        predictions[f"{name}_with_local_fluid"] = [
            stable_vote([classified[index], local[index], fluid[index]])
            for index in range(len(evidence))
        ]

    if secondary_transcript is not None:
        primary_prototypes = prototype_sets["local_all"]
        primary_prototype_matrix = normalized(
            np.stack([primary_prototypes[label] for label in labels])
        )
        secondary_segments = [
            segment for segment in secondary_transcript["segments"]
            if float(segment["start"]) < float(raw["limitSeconds"])
        ]
        secondary_tracklet_vectors: dict[tuple[int, str], list[tuple[np.ndarray, float]]] = {}
        for secondary in secondary_segments:
            key = (int(secondary["chunkIndex"]), secondary["speakerLabel"])
            secondary_start = float(secondary["start"])
            secondary_end = min(float(secondary["end"]), float(raw["limitSeconds"]))
            for index, turn in enumerate(turns):
                if not valid[index]:
                    continue
                overlap = min(secondary_end, float(turn["end"])) - max(
                    secondary_start, float(turn["start"])
                )
                if overlap > 0:
                    secondary_tracklet_vectors.setdefault(key, []).append(
                        (vectors[index], overlap)
                    )
        secondary_prototypes = {
            key: np.average(
                np.stack([item[0] for item in items]),
                axis=0,
                weights=np.array([item[1] for item in items]),
            )
            for key, items in secondary_tracklet_vectors.items()
        }
        secondary_identity: dict[tuple[int, str], str] = {}
        secondary_by_chunk: dict[int, list[tuple[int, str]]] = {}
        for key in secondary_prototypes:
            secondary_by_chunk.setdefault(key[0], []).append(key)
        for chunk, keys in secondary_by_chunk.items():
            keys.sort()
            rows = normalized(np.stack([secondary_prototypes[key] for key in keys]))
            scores = rows @ primary_prototype_matrix.T
            if len(keys) <= speaker_count:
                assignment = best_injective_mapping(scores.tolist())
            else:
                assignment = {
                    row: int(np.argmax(scores[row])) for row in range(len(keys))
                }
            for row, column in assignment.items():
                secondary_identity[keys[row]] = labels[column]

        secondary_for_primary: list[str] = []
        for turn in turns:
            start = float(turn["start"])
            end = float(turn["end"])
            overlap_by_identity: dict[str, float] = {}
            for secondary in secondary_segments:
                key = (int(secondary["chunkIndex"]), secondary["speakerLabel"])
                identity = secondary_identity.get(key)
                if identity is None:
                    continue
                overlap = min(end, float(secondary["end"])) - max(
                    start, float(secondary["start"])
                )
                if overlap > 0:
                    overlap_by_identity[identity] = overlap_by_identity.get(identity, 0) + overlap
            if overlap_by_identity:
                secondary_for_primary.append(
                    max(overlap_by_identity, key=lambda value: (overlap_by_identity[value], value))
                )
            else:
                midpoint = (start + end) / 2
                nearest = min(
                    secondary_segments,
                    key=lambda segment: (
                        min(
                            abs(midpoint - float(segment["start"])),
                            abs(midpoint - float(segment["end"])),
                        ),
                        int(segment["chunkIndex"]),
                        segment["speakerLabel"],
                    ),
                )
                secondary_for_primary.append(
                    secondary_identity[(int(nearest["chunkIndex"]), nearest["speakerLabel"])]
                )
        predictions["secondary_moss_aligned"] = secondary_for_primary
        multi_view_models = {
            "dual_moss_acoustic": [acoustic, local, secondary_for_primary],
            "dual_moss_fluid": [local, secondary_for_primary, fluid],
            "secondary_acoustic_fluid": [acoustic, secondary_for_primary, fluid],
            "dual_moss_acoustic_fluid": [acoustic, local, secondary_for_primary, fluid],
            "dual_moss_cross_chunk_acoustic": [
                cross_tracklet, local, secondary_for_primary
            ],
        }
        for name, views in multi_view_models.items():
            predictions[name] = [
                stable_vote([view[index] for view in views])
                for index in range(len(evidence))
            ]
        predictions["latent_dawid_skene_with_secondary"] = dawid_skene(
            [local, acoustic, fluid, cross_tracklet, secondary_for_primary],
            labels,
            durations,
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
    raw = json.loads(args.raw.read_text())
    if args.embedding_npz:
        replacement = np.load(args.embedding_npz)["embeddings"]
        if len(replacement) != len(raw["attributionEvidence"]):
            raise ValueError("replacement embedding count does not match trace")
        for index, vector in enumerate(replacement):
            raw["attributionEvidence"][index]["embedding"] = vector.tolist()
    transcript = json.loads(args.transcript.read_text())
    secondary = (
        json.loads(args.secondary_transcript.read_text())
        if args.secondary_transcript else None
    )
    predictions = build_predictions(raw, transcript, secondary)
    reference_masks, reference_labels, scorable, frame_count = scoring_inputs(
        raw, args.frame_step, args.collar
    )
    turns = raw["hypothesisTurns"]
    rows = []
    for name, labels in predictions.items():
        segments = [
            (labels[index], float(turn["start"]), float(turn["end"]))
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
    if raw.get("attributionTimelineTurns"):
        timeline_segments = [
            (turn["speakerId"], float(turn["start"]), float(turn["end"]))
            for turn in raw["attributionTimelineTurns"]
        ]
        result = score_view(
            "inferred_rank_fine_timeline",
            timeline_segments,
            reference_masks,
            reference_labels,
            scorable,
            args.frame_step,
            range(frame_count),
        )
        rows.append(
            {
                "model": "inferred_rank_fine_timeline",
                "accuracy": result["injective_accuracy"],
                "mapping": result["injective_mapping"],
            }
        )
    rows.sort(key=lambda row: (-row["accuracy"], row["model"]))
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
