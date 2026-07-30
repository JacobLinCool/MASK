#!/usr/bin/env python3
"""Materialize the frozen ERes2NetV2 attribution candidate as append-only raw evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evaluate_structural_models import build_predictions, normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-raw", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--embedding-npz", type=Path, required=True)
    parser.add_argument("--architecture-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt-id", default="1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = json.loads(args.base_raw.read_text())
    transcript = json.loads(args.transcript.read_text())
    embeddings_record = np.load(args.embedding_npz)
    architecture = json.loads(args.architecture_config.read_text())
    embeddings = embeddings_record["embeddings"].astype(np.float64)
    if len(embeddings) != len(raw["attributionEvidence"]):
        raise ValueError("embedding and evidence counts differ")

    # Prediction boundary: this block consumes no reference segment or scored outcome.
    inference_raw = {
        "attributionEvidence": [dict(item) for item in raw["attributionEvidence"]],
        "hypothesisTurns": raw["hypothesisTurns"],
        "limitSeconds": raw["limitSeconds"],
    }
    for index, vector in enumerate(embeddings):
        inference_raw["attributionEvidence"][index]["embedding"] = vector.tolist()
    predictions = build_predictions(inference_raw, transcript, None)
    model_name = "prototype_longest_half_with_local_fluid"
    acoustic_name = "prototype_longest_half"
    final_identities = predictions[model_name]
    acoustic_identities = predictions[acoustic_name]

    evidence = inference_raw["attributionEvidence"]
    labels = sorted({turn["speakerId"] for turn in raw["hypothesisTurns"]})
    durations = np.array(
        [float(turn["end"]) - float(turn["start"]) for turn in raw["hypothesisTurns"]]
    )
    local = [item.get("localSpeakerId") for item in evidence]
    prototypes = []
    for label in labels:
        members = [index for index, value in enumerate(local) if value == label]
        members = sorted(members, key=lambda index: (-durations[index], index))[
            : math.ceil(len(members) / 2)
        ]
        prototypes.append(np.average(embeddings[members], axis=0, weights=durations[members]))
    similarity = normalized(embeddings) @ normalized(np.stack(prototypes)).T
    independently_classified = [
        labels[int(index)] if local[row] is not None else labels[0]
        for row, index in enumerate(np.argmax(similarity, axis=1))
    ]
    if independently_classified != acoustic_identities:
        raise ValueError("materialized ERes2NetV2 classifier diverged from frozen predictor")

    raw["schemaVersion"] = 3
    raw["runId"] = args.run_id
    raw["attemptId"] = args.attempt_id
    raw["engineConfigPath"] = str(args.architecture_config.resolve())
    raw["engineConfigSHA256"] = hashlib.sha256(
        args.architecture_config.read_bytes()
    ).hexdigest()
    spec_path = args.architecture_config.parent.parent / "SPEC.md"
    raw["specSHA256"] = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    raw["centroidDimensions"] = {
        label: int(embeddings.shape[1]) for label in labels
    }
    raw["engineConfiguration"] = {
        "implementation": architecture["implementation"],
        "algorithmVersion": architecture["algorithmVersion"],
        "speakerRepresentation": str(embeddings_record["model_id"][0]),
        "prototypePolicy": "duration-weighted longest half per aligned identity",
        "decisionPolicy": "discrete majority of ERes2NetV2, MOSS-local, Fluid",
        "selectedSpeakerCount": str(len(labels)),
        "oracleSpeakerCount": "none",
        "accuracyDependentThreshold": "false",
        "referenceRTTMAtInference": "false",
    }
    raw["attributionDiagnostics"]["acousticObservationCount"] = int(len(embeddings))
    raw["attributionDiagnostics"]["speakerRepresentationDimensions"] = int(
        embeddings.shape[1]
    )
    raw["attributionDiagnostics"]["speakerRepresentationModel"] = str(
        embeddings_record["model_id"][0]
    )
    for index, turn in enumerate(raw["hypothesisTurns"]):
        turn["speakerId"] = final_identities[index]
    for index, item in enumerate(raw["attributionEvidence"]):
        item["embedding"] = embeddings[index].tolist()
        item["acousticSpeakerId"] = acoustic_identities[index]
        item["acousticSimilarityBySpeaker"] = {
            label: float(similarity[index, label_index])
            for label_index, label in enumerate(labels)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(raw, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
