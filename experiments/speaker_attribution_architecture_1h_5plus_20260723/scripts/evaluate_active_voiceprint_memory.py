#!/usr/bin/env python3
"""Evaluate human-confirmed active exemplar memory without score thresholds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from diagnose_attribution import score_view
from evaluate_structural_models import normalized, scoring_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--target-npz", type=Path, required=True)
    parser.add_argument("--initial-memory-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=[25, 50, 100, 200, 400, 800]
    )
    return parser.parse_args()


def stable_majority(values: list[int]) -> int:
    counts = Counter(values)
    largest = max(counts.values())
    return next(value for value in values if counts[value] == largest)


def unique_reference_at(
    midpoint: float, references: list[tuple[str, float, float]]
) -> str | None:
    active = {label for label, start, end in references if start <= midpoint < end}
    return next(iter(active)) if len(active) == 1 else None


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    budgets = sorted(set(args.budgets))
    if not budgets or budgets[0] <= 0:
        raise ValueError("active-label budgets must be positive")
    raw = json.loads(args.raw.read_text())
    target = np.load(args.target_npz, allow_pickle=False)
    initial = np.load(args.initial_memory_npz, allow_pickle=False)
    windows = normalized(target["window_embeddings"].astype(np.float64))
    owners = target["window_owner_indices"].astype(np.int64)
    starts = target["window_starts"].astype(np.float64)
    ends = target["window_ends"].astype(np.float64)
    memory = normalized(initial["window_embeddings"].astype(np.float64))
    memory_labels = initial["window_labels"].tolist()
    label_names = initial["profile_labels"].tolist()
    label_index = {label: index for index, label in enumerate(label_names)}
    encoded_memory = [label_index[label] for label in memory_labels]

    # Selection boundary: this ordering consumes embeddings and confirmed responses only.
    # Reference labels below simulate the user's response to each requested confirmation.
    nearest_memory_similarity = np.max(windows @ memory.T, axis=1)
    available = np.ones(len(windows), dtype=bool)
    references = [
        (item["speakerId"], float(item["start"]), float(item["end"]))
        for item in raw["referenceSegments"]
    ]
    confirmed_indexes = []
    confirmed_labels = []
    rejected_indexes = []
    snapshots: dict[int, tuple[np.ndarray, list[int]]] = {}
    while len(confirmed_indexes) < budgets[-1] and np.any(available):
        ranked = np.where(available, nearest_memory_similarity, np.inf)
        selected = int(np.argmin(ranked))
        available[selected] = False
        midpoint = (starts[selected] + ends[selected]) / 2
        response = unique_reference_at(midpoint, references)
        # A user can reject silence/overlap instead of assigning a false identity.
        if response is None or response not in label_index:
            rejected_indexes.append(selected)
        else:
            confirmed_indexes.append(selected)
            confirmed_labels.append(label_index[response])
            similarity = windows @ windows[selected]
            nearest_memory_similarity = np.maximum(
                nearest_memory_similarity, similarity
            )
            if len(confirmed_indexes) in budgets:
                snapshots[len(confirmed_indexes)] = (
                    np.asarray(confirmed_indexes, dtype=np.int64).copy(),
                    list(confirmed_labels),
                )
    if set(snapshots) != set(budgets):
        raise ValueError("not enough confirmable target windows for requested budgets")

    reference_masks, reference_labels, scorable, frame_count = scoring_inputs(
        raw, 0.01, 0.25
    )
    turns = raw["hypothesisTurns"]
    rows = []
    for budget in budgets:
        indexes, active_labels = snapshots[budget]
        bank = np.concatenate([memory, windows[indexes]], axis=0)
        bank_labels = np.asarray(encoded_memory + active_labels, dtype=np.int64)
        classified_windows = bank_labels[np.argmax(windows @ bank.T, axis=1)]
        classified_segments = np.asarray(
            [
                stable_majority(classified_windows[owners == index].tolist())
                for index in range(len(turns))
            ]
        )
        segments = [
            (
                label_names[int(classified_segments[index])],
                float(turn["start"]),
                float(turn["end"]),
            )
            for index, turn in enumerate(turns)
        ]
        result = score_view(
            f"active_voiceprint_memory_{budget}",
            segments,
            reference_masks,
            reference_labels,
            scorable,
            0.01,
            range(frame_count),
        )
        rows.append(
            {
                "confirmedWindowBudget": budget,
                "confirmedSeconds": budget * 1.5,
                "accuracy": result["injective_accuracy"],
                "mapping": result["injective_mapping"],
                "confirmedBySpeaker": {
                    label_names[index]: active_labels.count(index)
                    for index in range(len(label_names))
                },
            }
        )
    payload = {
        "schemaVersion": 1,
        "selection": "farthest from current voiceprint memory; no similarity threshold",
        "simulatedUserResponse": "assign unique active speaker or reject overlap/non-speech",
        "initialMemoryNPZ": str(args.initial_memory_npz),
        "targetNPZ": str(args.target_npz),
        "rejectedBeforeMaximumBudget": len(rejected_indexes),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
