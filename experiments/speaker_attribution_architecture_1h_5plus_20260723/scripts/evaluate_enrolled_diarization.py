#!/usr/bin/env python3
"""Evaluate exact-participant ERes2NetV2 enrolled diarization."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import optimize

from diagnose_attribution import score_view
from evaluate_structural_models import normalized, scoring_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--target-npz", type=Path, required=True)
    parser.add_argument("--enrollment-npz", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def stable_majority(values: list[int]) -> int:
    counts = Counter(values)
    largest = max(counts.values())
    return next(value for value in values if counts[value] == largest)


def compressed_windows(
    starts: np.ndarray, ends: np.ndarray, identities: np.ndarray, labels: list[str]
) -> list[tuple[str, float, float]]:
    order = np.argsort(starts, kind="stable")
    result: list[list[object]] = []
    for index in order:
        start = float(starts[index])
        end = float(ends[index])
        identity = labels[int(identities[index])]
        if not result:
            result.append([identity, start, end])
        elif identity == result[-1][0] and start <= float(result[-1][2]):
            result[-1][2] = max(float(result[-1][2]), end)
        else:
            if start < float(result[-1][2]):
                boundary = (float(result[-1][2]) + start) / 2
                result[-1][2] = boundary
                start = boundary
            result.append([identity, start, end])
    return [(str(identity), float(start), float(end)) for identity, start, end in result]


def build_predictions(
    raw: dict[str, object],
    transcript: dict[str, object],
    target: np.lib.npyio.NpzFile,
    enrollment: np.lib.npyio.NpzFile,
) -> dict[str, list[tuple[str, float, float]]]:
    """Reference-free prediction boundary."""
    profiles = normalized(enrollment["profiles"].astype(np.float64))
    profile_labels = enrollment["profile_labels"].tolist()
    if len(profiles) != int(raw["attributionDiagnostics"]["selectedSpeakerCount"]):
        raise ValueError("enrolled participant count and inferred recording rank differ")
    windows = normalized(target["window_embeddings"].astype(np.float64))
    segments = normalized(target["embeddings"].astype(np.float64))
    owners = target["window_owner_indices"].astype(np.int64)
    if len(segments) != len(raw["hypothesisTurns"]):
        raise ValueError("target segments and raw turns differ")

    window_scores = windows @ profiles.T
    enrollment_windows = normalized(
        enrollment["window_embeddings"].astype(np.float64)
    )
    enrollment_labels = enrollment["window_labels"].tolist()
    label_index = {label: index for index, label in enumerate(profile_labels)}
    encoded_enrollment = np.asarray(
        [label_index[label] for label in enrollment_labels], dtype=np.int64
    )
    window_identity_sets: dict[str, np.ndarray] = {
        "centroid_cosine": np.argmax(window_scores, axis=1)
    }
    exemplar_scores = windows @ enrollment_windows.T
    window_identity_sets["nearest_exemplar"] = encoded_enrollment[
        np.argmax(exemplar_scores, axis=1)
    ]
    top_count = len(profiles)
    top_exemplars = np.argpartition(
        exemplar_scores, -top_count, axis=1
    )[:, -top_count:]
    window_identity_sets["top_speaker_count_exemplar_vote"] = np.asarray(
        [
            stable_majority(encoded_enrollment[indexes].tolist())
            for indexes in top_exemplars
        ]
    )

    class_means = np.stack(
        [
            enrollment_windows[encoded_enrollment == identity].mean(axis=0)
            for identity in range(len(profiles))
        ]
    )
    residuals = np.concatenate(
        [
            enrollment_windows[encoded_enrollment == identity] - class_means[identity]
            for identity in range(len(profiles))
        ]
    )
    covariance = residuals.T @ residuals / max(
        len(residuals) - len(profiles), 1
    )
    metrics = {
        "pooled_full_lda": np.linalg.pinv(covariance, hermitian=True),
        "pooled_diagonal_lda": np.diag(
            1 / np.maximum(np.diag(covariance), np.finfo(np.float64).eps)
        ),
    }
    for name, metric in metrics.items():
        linear = windows @ metric @ class_means.T
        offset = 0.5 * np.einsum(
            "ki,ij,kj->k", class_means, metric, class_means
        )
        window_identity_sets[name] = np.argmax(linear - offset[None, :], axis=1)

    window_identities = window_identity_sets["centroid_cosine"]
    segment_centroid_identities = np.argmax(segments @ profiles.T, axis=1)
    segment_majority_identities = np.asarray(
        [
            stable_majority(window_identities[owners == index].tolist())
            for index in range(len(segments))
        ]
    )
    segment_score_sum_identities = np.asarray(
        [
            int(np.argmax(window_scores[owners == index].sum(axis=0)))
            for index in range(len(segments))
        ]
    )
    turns = raw["hypothesisTurns"]
    predictions = {}
    for name, identities in (
        ("enrolled_segment_centroid", segment_centroid_identities),
        ("enrolled_window_majority_per_segment", segment_majority_identities),
        ("enrolled_window_score_sum_per_segment", segment_score_sum_identities),
    ):
        predictions[name] = [
            (profile_labels[int(identities[index])], float(turn["start"]), float(turn["end"]))
            for index, turn in enumerate(turns)
        ]
    predictions["enrolled_window_timeline"] = compressed_windows(
        target["window_starts"],
        target["window_ends"],
        window_identities,
        profile_labels,
    )
    for classifier_name, classified_windows in window_identity_sets.items():
        classified_segments = np.asarray(
            [
                stable_majority(classified_windows[owners == index].tolist())
                for index in range(len(segments))
            ]
        )
        predictions[f"enrolled_{classifier_name}_window_majority"] = [
            (
                profile_labels[int(classified_segments[index])],
                float(turn["start"]),
                float(turn["end"]),
            )
            for index, turn in enumerate(turns)
        ]

    durations = np.asarray(
        [float(turn["end"]) - float(turn["start"]) for turn in turns]
    )

    def aligned_group_view(group_keys: list[object]) -> np.ndarray:
        result = np.full(len(segments), -1, dtype=np.int64)
        groups_by_scope: dict[object, list[object]] = {}
        for key in group_keys:
            scope = key[0] if isinstance(key, tuple) else "recording"
            groups_by_scope.setdefault(scope, []).append(key)
        for scope in sorted(groups_by_scope, key=str):
            keys = sorted(set(groups_by_scope[scope]), key=str)
            group_prototypes = []
            for key in keys:
                members = np.asarray(
                    [index for index, value in enumerate(group_keys) if value == key]
                )
                group_prototypes.append(
                    normalized(
                        np.average(
                            segments[members], axis=0, weights=durations[members]
                        )[None, :]
                    )[0]
                )
            scores = np.stack(group_prototypes) @ profiles.T
            rows, columns = optimize.linear_sum_assignment(scores, maximize=True)
            assigned = np.full(len(keys), -1, dtype=np.int64)
            assigned[rows] = columns
            assigned[assigned < 0] = np.argmax(scores[assigned < 0], axis=1)
            identity_by_key = {
                key: int(assigned[index]) for index, key in enumerate(keys)
            }
            for index, key in enumerate(group_keys):
                if (key[0] if isinstance(key, tuple) else "recording") == scope:
                    result[index] = identity_by_key[key]
        if np.any(result < 0):
            raise ValueError("enrolled group alignment left an unassigned segment")
        return result

    transcript_segments = transcript["segments"]
    if len(transcript_segments) != len(segments):
        raise ValueError("transcript and target segments differ")
    moss_tracklet_keys = [
        (int(item["chunkIndex"]), str(item["speakerLabel"]))
        for item in transcript_segments
    ]
    moss_identities = aligned_group_view(moss_tracklet_keys)
    evidence = raw["attributionEvidence"]
    fluid_identities = aligned_group_view(
        [str(item["fluidSpeakerId"]) for item in evidence]
    )
    acoustic_identities = window_identity_sets["centroid_cosine"]
    acoustic_segments = np.asarray(
        [
            stable_majority(acoustic_identities[owners == index].tolist())
            for index in range(len(segments))
        ]
    )
    discrete_views = {
        "moss_tracklet": moss_identities,
        "fluid": fluid_identities,
    }
    for name, identities in discrete_views.items():
        predictions[f"enrolled_aligned_{name}"] = [
            (profile_labels[int(identities[index])], float(turn["start"]), float(turn["end"]))
            for index, turn in enumerate(turns)
        ]
    for name, views in {
        "acoustic_moss_fluid": [acoustic_segments, moss_identities, fluid_identities],
    }.items():
        identities = np.asarray(
            [
                stable_majority([int(view[index]) for view in views])
                for index in range(len(segments))
            ]
        )
        predictions[f"enrolled_vote_{name}"] = [
            (profile_labels[int(identities[index])], float(turn["start"]), float(turn["end"]))
            for index, turn in enumerate(turns)
        ]
    return predictions


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = json.loads(args.raw.read_text())
    transcript = json.loads(args.transcript.read_text())
    target = np.load(args.target_npz, allow_pickle=False)
    enrollment = np.load(args.enrollment_npz, allow_pickle=False)
    predictions = build_predictions(raw, transcript, target, enrollment)

    reference_masks, reference_labels, scorable, frame_count = scoring_inputs(
        raw, 0.01, 0.25
    )
    rows = []
    for name, segments in predictions.items():
        result = score_view(
            name,
            segments,
            reference_masks,
            reference_labels,
            scorable,
            0.01,
            range(frame_count),
        )
        rows.append(
            {
                "model": name,
                "accuracy": result["injective_accuracy"],
                "mapping": result["injective_mapping"],
                "hypothesisTurnCount": len(segments),
            }
        )
    rows.sort(key=lambda row: (-row["accuracy"], row["model"]))
    payload = {
        "schemaVersion": 1,
        "raw": str(args.raw),
        "targetNPZ": str(args.target_npz),
        "enrollmentNPZ": str(args.enrollment_npz),
        "transcript": str(args.transcript),
        "enrolledSpeakerCount": int(len(enrollment["profiles"])),
        "enrollmentWindowCounts": {
            str(label): int(count)
            for label, count in zip(
                enrollment["profile_labels"],
                enrollment["profile_window_counts"],
                strict=True,
            )
        },
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
