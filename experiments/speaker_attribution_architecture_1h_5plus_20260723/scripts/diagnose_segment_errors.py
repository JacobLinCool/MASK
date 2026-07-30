#!/usr/bin/env python3
"""Describe development errors; this module never constructs predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from diagnose_attribution import best_injective_mapping, nearest_fill, rasterize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.raw.read_text())
    transcript = json.loads(args.transcript.read_text())
    step = 0.01
    frame_count = int(float(raw["limitSeconds"]) // step)
    references = [
        (segment["speakerId"], float(segment["start"]), float(segment["end"]))
        for segment in raw["referenceSegments"]
    ]
    reference_labels = sorted({label for label, _, _ in references})
    reference_masks = rasterize(references, reference_labels, frame_count, step)
    turns = raw["hypothesisTurns"]
    hypothesis_labels = sorted({turn["speakerId"] for turn in turns})
    hypothesis_masks = rasterize(
        [(turn["speakerId"], float(turn["start"]), float(turn["end"])) for turn in turns],
        hypothesis_labels,
        frame_count,
        step,
    )
    hypothesis = nearest_fill(hypothesis_masks)
    weights = [[0 for _ in reference_labels] for _ in hypothesis_labels]
    for frame in range(frame_count):
        if reference_masks[frame].bit_count() == 1 and hypothesis[frame] >= 0:
            reference = reference_masks[frame].bit_length() - 1
            weights[hypothesis[frame]][reference] += 1
    mapping = best_injective_mapping(weights)

    rows = []
    for index, (turn, evidence, segment) in enumerate(
        zip(turns, raw["attributionEvidence"], transcript["segments"], strict=True)
    ):
        first = max(0, round(float(turn["start"]) / step))
        stop = min(frame_count, round(float(turn["end"]) / step))
        counts: Counter[int] = Counter()
        for frame in range(first, stop):
            mask = reference_masks[frame]
            if mask.bit_count() == 1:
                counts[mask.bit_length() - 1] += 1
        if not counts:
            continue
        reference_index, count = counts.most_common(1)[0]
        hypothesis_index = hypothesis_labels.index(turn["speakerId"])
        predicted_reference = mapping[hypothesis_index]
        if predicted_reference == reference_index:
            continue
        similarities = sorted(
            evidence["acousticSimilarityBySpeaker"].items(),
            key=lambda item: (-item[1], item[0]),
        )
        rows.append(
            {
                "index": index,
                "start": turn["start"],
                "end": turn["end"],
                "duration": float(turn["end"]) - float(turn["start"]),
                "reference": reference_labels[reference_index],
                "predicted": reference_labels[predicted_reference],
                "dominantReferenceFraction": count / max(stop - first, 1),
                "globalSpeakerId": turn["speakerId"],
                "localSpeakerId": evidence.get("localSpeakerId"),
                "fluidSpeakerId": evidence.get("fluidSpeakerId"),
                "acousticSpeakerId": evidence.get("acousticSpeakerId"),
                "acousticRanking": similarities,
                "chunkIndex": segment["chunkIndex"],
                "mossSpeakerLabel": segment["speakerLabel"],
                "text": segment["text"],
            }
        )
    rows.sort(key=lambda row: (-row["duration"], row["index"]))
    print(json.dumps({"mapping": mapping, "errors": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
