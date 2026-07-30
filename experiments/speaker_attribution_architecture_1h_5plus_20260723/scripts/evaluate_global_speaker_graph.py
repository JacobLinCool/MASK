#!/usr/bin/env python3
"""Evaluate recording-global, threshold-free speaker identity architectures.

The prediction half consumes only MOSS segments and ERes2NetV2 embeddings. References
are passed exclusively to the scoring half after every candidate prediction is frozen.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import optimize, sparse
from scipy.sparse import linalg as sparse_linalg

from diagnose_attribution import score_view
from evaluate_structural_models import normalized, scoring_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--embedding-npz", type=Path, required=True)
    parser.add_argument("--spatial-npz", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def stable_majority(values: list[int]) -> int:
    counts = Counter(values)
    largest = max(counts.values())
    return next(value for value in values if counts[value] == largest)


def spherical_kmeans(values: np.ndarray, cluster_count: int) -> np.ndarray:
    """Deterministic spherical k-means with geometry-only farthest-first seeds."""
    x = normalized(values.astype(np.float64))
    center = normalized(x.mean(axis=0, keepdims=True))[0]
    seeds = [int(np.argmin(x @ center))]
    nearest = x @ x[seeds[0]]
    while len(seeds) < cluster_count:
        next_seed = int(np.argmin(nearest))
        seeds.append(next_seed)
        nearest = np.maximum(nearest, x @ x[next_seed])
    centroids = x[seeds]
    previous: np.ndarray | None = None
    for _ in range(100):
        assignments = np.argmax(x @ centroids.T, axis=1)
        if previous is not None and np.array_equal(assignments, previous):
            break
        previous = assignments
        updated = []
        for cluster in range(cluster_count):
            members = x[assignments == cluster]
            if len(members) == 0:
                residual = np.max(x @ centroids.T, axis=1)
                updated.append(x[int(np.argmin(residual))])
            else:
                updated.append(normalized(members.mean(axis=0, keepdims=True))[0])
        centroids = np.stack(updated)
    return np.argmax(x @ centroids.T, axis=1)


def official_spectral(values: np.ndarray, cluster_count: int) -> np.ndarray:
    """3D-Speaker's fixed p=0.012 spectral topology with deterministic k-means."""
    x = normalized(values.astype(np.float64))
    count = len(x)
    retained = max(6, int(0.012 * count))
    similarity = x @ x.T
    columns = np.argpartition(similarity, -retained, axis=1)[:, -retained:]
    rows = np.repeat(np.arange(count), retained)
    columns_flat = columns.reshape(-1)
    data = similarity[rows, columns_flat]
    directed = sparse.csr_matrix((data, (rows, columns_flat)), shape=(count, count))
    affinity = (directed + directed.T) * 0.5
    affinity.setdiag(0)
    affinity.eliminate_zeros()
    degree = np.asarray(abs(affinity).sum(axis=1)).reshape(-1)
    laplacian = sparse.diags(degree) - affinity
    _, eigenvectors = sparse_linalg.eigsh(
        laplacian, k=cluster_count, which="SM", v0=np.ones(count)
    )
    return spherical_kmeans(eigenvectors, cluster_count)


def aggregate_window_labels(
    window_labels: np.ndarray, owners: np.ndarray, segment_count: int
) -> list[int]:
    return [
        stable_majority(window_labels[owners == index].tolist())
        for index in range(segment_count)
    ]


def tracklet_records(
    transcript: dict[str, object], record: np.lib.npyio.NpzFile
) -> tuple[list[tuple[int, str]], np.ndarray, np.ndarray, list[tuple[int, str]]]:
    segments = transcript["segments"]
    owners = record["window_owner_indices"].astype(np.int64)
    windows = normalized(record["window_embeddings"].astype(np.float64))
    segment_keys = [
        (int(segment["chunkIndex"]), str(segment["speakerLabel"]))
        for segment in segments
    ]
    keys = sorted(set(segment_keys))
    prototypes = []
    weights = []
    for key in keys:
        segment_indexes = np.asarray(
            [index for index, value in enumerate(segment_keys) if value == key],
            dtype=np.int64,
        )
        selected = np.isin(owners, segment_indexes)
        members = windows[selected]
        prototypes.append(normalized(members.mean(axis=0, keepdims=True))[0])
        weights.append(float(np.sum(record["window_ends"][selected] - record["window_starts"][selected])))
    return keys, np.stack(prototypes), np.asarray(weights), segment_keys


def assign_chunk_injectively(scores: np.ndarray) -> np.ndarray:
    """Use every identity at most once in a chunk; surplus tracklets merge acoustically."""
    result = np.full(scores.shape[0], -1, dtype=np.int64)
    rows, columns = optimize.linear_sum_assignment(scores, maximize=True)
    result[rows] = columns
    for row in np.flatnonzero(result < 0):
        result[row] = int(np.argmax(scores[row]))
    return result


def constrained_tracklet_alignment(
    keys: list[tuple[int, str]],
    prototypes: np.ndarray,
    weights: np.ndarray,
    segment_keys: list[tuple[int, str]],
    cluster_count: int,
) -> list[int]:
    """Hard-EM on whole-recording tracklets with chunk-local cannot-link structure."""
    by_chunk: dict[int, list[int]] = {}
    for index, (chunk, _) in enumerate(keys):
        by_chunk.setdefault(chunk, []).append(index)
    anchor_chunk = max(
        (chunk for chunk, indexes in by_chunk.items() if len(indexes) >= cluster_count),
        key=lambda chunk: (float(weights[by_chunk[chunk]].sum()), -chunk),
    )
    anchor_indexes = sorted(
        by_chunk[anchor_chunk], key=lambda index: (-weights[index], keys[index])
    )[:cluster_count]
    identity_prototypes = prototypes[anchor_indexes].copy()
    assignments = np.full(len(keys), -1, dtype=np.int64)
    previous: np.ndarray | None = None
    for _ in range(100):
        for chunk in sorted(by_chunk):
            indexes = by_chunk[chunk]
            scores = prototypes[indexes] @ identity_prototypes.T
            assignments[indexes] = assign_chunk_injectively(scores)
        if previous is not None and np.array_equal(assignments, previous):
            break
        previous = assignments.copy()
        identity_prototypes = np.stack(
            [
                normalized(
                    np.average(
                        prototypes[assignments == identity],
                        axis=0,
                        weights=weights[assignments == identity],
                    )[None, :]
                )[0]
                for identity in range(cluster_count)
            ]
        )
    identity_by_key = {key: int(assignments[index]) for index, key in enumerate(keys)}
    return [identity_by_key[key] for key in segment_keys]


def build_predictions(
    raw: dict[str, object],
    transcript: dict[str, object],
    record: np.lib.npyio.NpzFile,
    spatial_record: np.lib.npyio.NpzFile | None,
) -> dict[str, list[int]]:
    """Reference-free prediction boundary."""
    segment_count = len(transcript["segments"])
    cluster_count = int(raw["attributionDiagnostics"]["selectedSpeakerCount"])
    owners = record["window_owner_indices"].astype(np.int64)
    windows = record["window_embeddings"].astype(np.float64)
    segments = record["embeddings"].astype(np.float64)
    keys, tracklets, weights, segment_keys = tracklet_records(transcript, record)

    predictions: dict[str, list[int]] = {}
    predictions["official_spectral_windows"] = aggregate_window_labels(
        official_spectral(windows, cluster_count), owners, segment_count
    )
    predictions["spherical_kmeans_windows"] = aggregate_window_labels(
        spherical_kmeans(windows, cluster_count), owners, segment_count
    )
    predictions["official_spectral_segments"] = official_spectral(
        segments, cluster_count
    ).tolist()
    predictions["spherical_kmeans_segments"] = spherical_kmeans(
        segments, cluster_count
    ).tolist()
    tracklet_cluster = spherical_kmeans(tracklets, cluster_count)
    label_by_key = {key: int(tracklet_cluster[index]) for index, key in enumerate(keys)}
    predictions["spherical_kmeans_tracklets"] = [label_by_key[key] for key in segment_keys]
    predictions["constrained_tracklet_alignment"] = constrained_tracklet_alignment(
        keys, tracklets, weights, segment_keys, cluster_count
    )
    if spatial_record is not None:
        for key in ("ipd", "gcc", "ild"):
            if len(spatial_record[key]) != len(windows):
                raise ValueError(f"spatial {key} window count does not match ERes2NetV2")
        if not np.array_equal(
            spatial_record["window_owner_indices"], record["window_owner_indices"]
        ):
            raise ValueError("spatial and ERes2NetV2 window owners differ")
        views = {
            "eres": normalized(windows),
            "ipd": normalized(spatial_record["ipd"].astype(np.float64)),
            "gcc": normalized(spatial_record["gcc"].astype(np.float64)),
            "ild": normalized(spatial_record["ild"].astype(np.float64)),
        }
        feature_sets = {
            "spatial_ipd": views["ipd"],
            "spatial_gcc": views["gcc"],
            "spatial_ild": views["ild"],
            "spatial_ipd_gcc": normalized(
                np.concatenate([views["ipd"], views["gcc"]], axis=1)
            ),
            "spatial_all": normalized(
                np.concatenate([views["ipd"], views["gcc"], views["ild"]], axis=1)
            ),
            "joint_eres_ipd": normalized(
                np.concatenate([views["eres"], views["ipd"]], axis=1)
            ),
            "joint_eres_gcc": normalized(
                np.concatenate([views["eres"], views["gcc"]], axis=1)
            ),
            "joint_eres_spatial": normalized(
                np.concatenate(
                    [views["eres"], views["ipd"], views["gcc"], views["ild"]],
                    axis=1,
                )
            ),
        }
        for name, features in feature_sets.items():
            predictions[f"{name}_spherical_windows"] = aggregate_window_labels(
                spherical_kmeans(features, cluster_count), owners, segment_count
            )
            predictions[f"{name}_spectral_windows"] = aggregate_window_labels(
                official_spectral(features, cluster_count), owners, segment_count
            )
    return predictions


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = json.loads(args.raw.read_text())
    transcript = json.loads(args.transcript.read_text())
    record = np.load(args.embedding_npz, allow_pickle=False)
    spatial_record = (
        np.load(args.spatial_npz, allow_pickle=False) if args.spatial_npz else None
    )
    predictions = build_predictions(raw, transcript, record, spatial_record)

    reference_masks, reference_labels, scorable, frame_count = scoring_inputs(
        raw, 0.01, 0.25
    )
    turns = raw["hypothesisTurns"]
    rows = []
    for name, identities in predictions.items():
        result = score_view(
            name,
            [
                (f"G{identities[index] + 1:02d}", float(turn["start"]), float(turn["end"]))
                for index, turn in enumerate(turns)
            ],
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
            }
        )
    rows.sort(key=lambda row: (-row["accuracy"], row["model"]))
    payload = {
        "schemaVersion": 1,
        "raw": str(args.raw),
        "transcript": str(args.transcript),
        "embeddingNPZ": str(args.embedding_npz),
        "spatialNPZ": str(args.spatial_npz) if args.spatial_npz else None,
        "speakerCount": int(raw["attributionDiagnostics"]["selectedSpeakerCount"]),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
