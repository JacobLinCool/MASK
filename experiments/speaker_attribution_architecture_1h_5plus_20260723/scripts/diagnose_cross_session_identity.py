#!/usr/bin/env python3
"""Check whether session-local RTTM labels denote the same physical speakers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import optimize

from evaluate_structural_models import normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-npz", type=Path, required=True)
    parser.add_argument("--first-rttm", type=Path, required=True)
    parser.add_argument("--second-rttm", type=Path, required=True)
    parser.add_argument("--second-offset", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_rttm(path: Path) -> list[tuple[str, float, float]]:
    result = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start = float(fields[3])
            result.append((fields[7], start, start + float(fields[4])))
    return result


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = np.load(args.embedding_npz, allow_pickle=False)
    embeddings = normalized(record["window_embeddings"].astype(np.float64))
    midpoints = (record["window_starts"] + record["window_ends"]) / 2
    sessions = [read_rttm(args.first_rttm), read_rttm(args.second_rttm)]
    offsets = [0.0, args.second_offset]
    labels = [sorted({label for label, _, _ in session}) for session in sessions]
    profiles = []
    counts = []
    for session_index, session in enumerate(sessions):
        by_label = []
        by_label_counts = []
        for label in labels[session_index]:
            selected = []
            for index, midpoint in enumerate(midpoints):
                local_time = midpoint - offsets[session_index]
                active = {
                    active_label
                    for active_label, start, end in session
                    if start <= local_time < end
                }
                if active == {label}:
                    selected.append(index)
            if not selected:
                raise ValueError(f"session {session_index} label {label} has no clean window")
            by_label.append(
                normalized(embeddings[selected].mean(axis=0, keepdims=True))[0]
            )
            by_label_counts.append(len(selected))
        profiles.append(np.stack(by_label))
        counts.append(by_label_counts)
    cosine = profiles[0] @ profiles[1].T
    rows, columns = optimize.linear_sum_assignment(cosine, maximize=True)
    identity_columns = [labels[1].index(label) for label in labels[0]]
    payload = {
        "schemaVersion": 1,
        "labelsFirst": labels[0],
        "labelsSecond": labels[1],
        "cleanWindowCounts": counts,
        "cosineMatrix": cosine.tolist(),
        "sameNumberMeanCosine": float(
            np.mean([cosine[row, identity_columns[row]] for row in range(len(labels[0]))])
        ),
        "optimalMeanCosine": float(np.mean(cosine[rows, columns])),
        "optimalAssignment": {
            labels[0][row]: labels[1][column]
            for row, column in zip(rows, columns, strict=True)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
