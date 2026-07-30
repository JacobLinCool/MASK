#!/usr/bin/env python3
"""Score completed development RTTMs without exposing references to inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


class ScoringError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise ScoringError(f"manifest does not exist: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ScoringError(f"manifest is empty: {path}")
    return rows


def resolved_path(value: object, base: Path, label: str) -> Path:
    if not isinstance(value, str):
        raise ScoringError(f"{label} is missing")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise ScoringError(f"{label} does not exist: {path}")
    return path


def atomic_json(path: Path, value: object) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--model-bundle", type=Path, required=True)
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempt-id", default="1")
    arguments = parser.parse_args()

    scorer = arguments.scorer.resolve()
    acceptance_path = arguments.acceptance.resolve()
    recipe_path = arguments.recipe.resolve()
    model_bundle = arguments.model_bundle.resolve()
    inference_manifest = arguments.inference_manifest.resolve()
    reference_manifest = arguments.reference_manifest.resolve()
    predictions = arguments.predictions.resolve()
    output = arguments.output.resolve()
    for path, label in (
        (scorer, "scorer"),
        (acceptance_path, "acceptance contract"),
        (recipe_path, "recipe"),
        (model_bundle, "model bundle"),
    ):
        if not path.is_file():
            raise ScoringError(f"{label} does not exist: {path}")
    if output.exists():
        raise ScoringError(f"output already exists: {output}")
    if not predictions.is_dir():
        raise ScoringError(f"prediction directory does not exist: {predictions}")

    inference_rows = read_jsonl(inference_manifest)
    reference_rows = read_jsonl(reference_manifest)
    inference_by_id: dict[str, dict[str, object]] = {}
    reference_by_id: dict[str, dict[str, object]] = {}
    for row in inference_rows:
        recording_id = str(row.get("recording_id", ""))
        if not recording_id or recording_id in inference_by_id:
            raise ScoringError("inference manifest has missing or duplicate recording id")
        forbidden = ("rttm_filepath", "rttm_path", "num_speakers")
        if any(key in row for key in forbidden):
            raise ScoringError(
                f"{recording_id}: inference manifest contains reference information"
            )
        inference_by_id[recording_id] = row
    for row in reference_rows:
        recording_id = str(row.get("recording_id", ""))
        if not recording_id or recording_id in reference_by_id:
            raise ScoringError("reference manifest has missing or duplicate recording id")
        if row.get("rttm_filepath") is None or row.get("num_speakers") is None:
            raise ScoringError(f"{recording_id}: incomplete reference row")
        reference_by_id[recording_id] = row
    if inference_by_id.keys() != reference_by_id.keys():
        raise ScoringError("inference and reference manifests contain different recordings")

    acceptance = json.loads(acceptance_path.read_text())
    required_duration = float(acceptance["requiredDurationSeconds"])
    output.mkdir(parents=True)
    scores: list[dict[str, object]] = []
    for recording_id in sorted(inference_by_id):
        inference = inference_by_id[recording_id]
        reference = reference_by_id[recording_id]
        if abs(float(inference.get("duration", -1)) - required_duration) > 0.01:
            raise ScoringError(f"{recording_id}: inference duration violates acceptance")
        if inference.get("language") != reference.get("language"):
            raise ScoringError(f"{recording_id}: manifest language mismatch")
        audio = resolved_path(
            inference.get("audio_filepath"), inference_manifest.parent, "audio"
        )
        reference_rttm = resolved_path(
            reference.get("rttm_filepath"), reference_manifest.parent, "reference RTTM"
        )
        hypothesis = predictions / f"{recording_id}.rttm"
        if not hypothesis.is_file():
            raise ScoringError(f"missing hypothesis RTTM: {hypothesis}")
        score_path = output / f"{recording_id}.score.json"
        command = [
            str(scorer),
            "score-rttm",
            "--acceptance", str(acceptance_path),
            "--recipe", str(recipe_path),
            "--model", str(model_bundle),
            "--inference-manifest", str(inference_manifest),
            "--audio", str(audio),
            "--reference-rttm", str(reference_rttm),
            "--hypothesis-rttm", str(hypothesis),
            "--recording-id", recording_id,
            "--language", str(inference["language"]),
            "--output", str(score_path),
            "--attempt-id", str(arguments.attempt_id),
        ]
        completed = subprocess.run(command, text=True, capture_output=True)
        if completed.returncode != 0:
            raise ScoringError(
                f"scorer failed for {recording_id}: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        score = json.loads(score_path.read_text())
        scores.append(score)

    minimum = min(float(score["value"]) for score in scores)
    threshold = float(acceptance["minimumExclusiveAccuracy"])
    summary = {
        "schemaVersion": 1,
        "experimentId": acceptance["experimentId"],
        "scope": "development",
        "modelBundleSHA256": sha256(model_bundle),
        "recipeSHA256": sha256(recipe_path),
        "inferenceManifestSHA256": sha256(inference_manifest),
        "referenceManifestSHA256": sha256(reference_manifest),
        "aggregation": "minimum_recording_score",
        "minimumRecordingScore": minimum,
        "minimumExclusiveAccuracy": threshold,
        "passesDevelopmentTarget": minimum > threshold,
        "recordings": [
            {
                "recordingId": score["recordingId"],
                "language": score["language"],
                "value": score["value"],
                "der": score["der"],
                "scorePath": f"{score['recordingId']}.score.json",
            }
            for score in scores
        ],
    }
    atomic_json(output / "DEVELOPMENT_SCORE_SUMMARY.json", summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ScoringError, OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
