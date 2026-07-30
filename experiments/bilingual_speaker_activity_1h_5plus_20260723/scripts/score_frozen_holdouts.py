#!/usr/bin/env python3
"""Score the six returned predictions once, after reference-free inference."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

from holdout_inference_contract import (
    ARCHITECTURE_ID,
    MANIFEST_FIELDS,
    HoldoutContractError,
    sha256,
    validate_inference_corpus,
    validate_model_bundle,
)


class FinalScoringError(RuntimeError):
    pass


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FinalScoringError(f"manifest does not exist: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise FinalScoringError(f"manifest is empty or invalid: {path}")
    return rows


def resolve_file(value: object, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise FinalScoringError(f"{label} path is missing")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise FinalScoringError(f"{label} does not exist: {path}")
    return path


def validate_reference_manifest(
    path: Path,
    preparation_freeze_path: Path,
    inference_rows: list[dict[str, object]],
    inference_corpus: Path,
) -> dict[str, dict[str, object]]:
    reference_fields = set(MANIFEST_FIELDS) | {"num_speakers", "rttm_filepath"}
    rows = read_jsonl(path)
    if len(rows) != 6:
        raise FinalScoringError("final reference manifest must contain exactly six rows")
    preparation_freeze = json.loads(preparation_freeze_path.read_text())
    generated = preparation_freeze.get("generatedFilesSHA256")
    inventory = preparation_freeze.get("records")
    if (
        preparation_freeze.get("schemaVersion") != 1
        or preparation_freeze.get("scope") != "full"
        or not isinstance(generated, dict)
        or generated.get("holdout_reference_manifest.jsonl") != sha256(path)
        or not isinstance(inventory, list)
    ):
        raise FinalScoringError("reference manifest is not tied to a full corpus freeze")
    frozen_holdouts = {
        str(record.get("recordingId")): record
        for record in inventory
        if isinstance(record, dict) and record.get("split") == "holdout"
    }
    if len(frozen_holdouts) != 6:
        raise FinalScoringError("preparation freeze must inventory exactly six holdouts")
    by_id: dict[str, dict[str, object]] = {}
    for row in rows:
        if set(row) != reference_fields:
            raise FinalScoringError("final reference manifest fields do not match schema")
        recording_id = row["recording_id"]
        if not isinstance(recording_id, str) or recording_id in by_id:
            raise FinalScoringError("final reference manifest has invalid recording IDs")
        if (
            not isinstance(row["num_speakers"], int)
            or row["num_speakers"] < 5
        ):
            raise FinalScoringError(
                f"{recording_id}: final reference has fewer than five speakers"
            )
        rttm = resolve_file(row["rttm_filepath"], path.parent, "reference RTTM")
        audio = resolve_file(row["audio_filepath"], path.parent, "reference audio")
        frozen = frozen_holdouts.get(recording_id)
        if (
            frozen is None
            or frozen.get("language") != row["language"]
            or frozen.get("durationSeconds") != row["duration"]
            or frozen.get("referenceSpeakerCount") != row["num_speakers"]
            or frozen.get("audioSHA256") != sha256(audio)
            or frozen.get("rttmSHA256") != sha256(rttm)
        ):
            raise FinalScoringError(
                f"{recording_id}: reference row differs from preparation freeze"
            )
        by_id[recording_id] = row
    inference_by_id = {str(row["recording_id"]): row for row in inference_rows}
    if by_id.keys() != inference_by_id.keys():
        raise FinalScoringError(
            "reference and inference manifests contain different recordings"
        )
    for recording_id, reference in by_id.items():
        inference = inference_by_id[recording_id]
        if (
            reference["language"] != inference["language"]
            or reference["duration"] != inference["duration"]
        ):
            raise FinalScoringError(f"{recording_id}: final manifest metadata mismatch")
        packaged_audio = resolve_file(
            inference["audio_filepath"], inference_corpus, "frozen inference audio"
        )
        reference_audio = resolve_file(
            reference["audio_filepath"], path.parent, "reference audio"
        )
        if sha256(packaged_audio) != sha256(reference_audio):
            raise FinalScoringError(
                f"{recording_id}: scored audio differs from frozen reference source"
            )
    return by_id


def validate_gpu_output(
    gpu_output: Path,
    inference_rows: list[dict[str, object]],
    model_bundle: Path,
    recipe: Path,
    inference_corpus: Path,
) -> dict[str, Path]:
    completion_path = gpu_output / "HOLDOUT_INFERENCE_COMPLETE.json"
    if not completion_path.is_file():
        raise FinalScoringError("GPU output has no frozen holdout completion evidence")
    completion = json.loads(completion_path.read_text())
    if (
        completion.get("schemaVersion") != 1
        or completion.get("status")
        != "frozen-holdout-inference-attempt-1-complete"
        or completion.get("architectureId") != ARCHITECTURE_ID
        or completion.get("attemptId") != "1"
        or completion.get("decode") != "categorical-argmax"
        or completion.get("modelBundleSHA256") != sha256(model_bundle)
        or completion.get("recipeSHA256") != sha256(recipe)
        or completion.get("inferenceCorpusFreezeSHA256")
        != sha256(inference_corpus / "INFERENCE_FREEZE.json")
        or completion.get("inferenceManifestSHA256")
        != sha256(inference_corpus / "inference_manifest.jsonl")
        or completion.get("recordingCount") != 6
        or completion.get("referenceAvailableAtInference") is not False
        or completion.get("containsReferenceRTTM") is not False
        or completion.get("containsReferenceSpeakerCount") is not False
    ):
        raise FinalScoringError("GPU completion violates frozen attempt-1 provenance")
    predictions = completion.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != 6:
        raise FinalScoringError("GPU completion must inventory exactly six predictions")
    expected_ids = {str(row["recording_id"]) for row in inference_rows}
    by_id: dict[str, Path] = {}
    prediction_directory = gpu_output / "predictions"
    for record in predictions:
        if not isinstance(record, dict):
            raise FinalScoringError("GPU prediction evidence is invalid")
        recording_id = record.get("recordingId")
        if (
            not isinstance(recording_id, str)
            or recording_id in by_id
            or not isinstance(record.get("sha256"), str)
        ):
            raise FinalScoringError("GPU prediction evidence has invalid recording IDs")
        prediction = prediction_directory / f"{recording_id}.rttm"
        if not prediction.is_file() or sha256(prediction) != record["sha256"]:
            raise FinalScoringError(f"GPU prediction hash mismatch: {recording_id}")
        by_id[recording_id] = prediction
    if by_id.keys() != expected_ids:
        raise FinalScoringError("GPU prediction inventory differs from inference corpus")
    observed_rttms = set(prediction_directory.glob("*.rttm"))
    if observed_rttms != set(by_id.values()):
        raise FinalScoringError("GPU prediction directory contains untracked RTTMs")
    return by_id


def journal(path: Path, value: dict[str, object]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--model-bundle", type=Path, required=True)
    parser.add_argument("--inference-corpus", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--preparation-freeze", type=Path, required=True)
    parser.add_argument("--gpu-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    scorer = resolve_file(arguments.scorer, Path.cwd(), "scorer")
    acceptance = resolve_file(arguments.acceptance, Path.cwd(), "acceptance")
    recipe = resolve_file(arguments.recipe, Path.cwd(), "recipe")
    model_bundle = resolve_file(arguments.model_bundle, Path.cwd(), "model bundle")
    inference_corpus = arguments.inference_corpus.resolve()
    reference_manifest = arguments.reference_manifest.resolve()
    preparation_freeze = arguments.preparation_freeze.resolve()
    gpu_output = arguments.gpu_output.resolve()
    output = arguments.output.resolve()
    if output.exists():
        raise FinalScoringError(f"output already exists: {output}")

    inference_rows, _ = validate_inference_corpus(inference_corpus)
    validate_model_bundle(model_bundle, recipe)
    references = validate_reference_manifest(
        reference_manifest,
        preparation_freeze,
        inference_rows,
        inference_corpus,
    )
    predictions = validate_gpu_output(
        gpu_output, inference_rows, model_bundle, recipe, inference_corpus
    )
    output.mkdir(parents=True)
    score_directory = output / "scores"
    score_directory.mkdir()
    journal_path = output / "SCORING_STAGES.jsonl"
    score_paths: list[Path] = []
    for row in sorted(
        inference_rows,
        key=lambda value: (str(value["language"]), str(value["recording_id"])),
    ):
        recording_id = str(row["recording_id"])
        audio = resolve_file(
            row["audio_filepath"],
            inference_corpus,
            "frozen inference audio",
        )
        reference = references[recording_id]
        reference_rttm = resolve_file(
            reference["rttm_filepath"], reference_manifest.parent, "reference RTTM"
        )
        score_path = score_directory / f"{recording_id}.score.json"
        command = [
            str(scorer),
            "score-rttm",
            "--acceptance",
            str(acceptance),
            "--recipe",
            str(recipe),
            "--model",
            str(model_bundle),
            "--inference-manifest",
            str(inference_corpus / "inference_manifest.jsonl"),
            "--audio",
            str(audio),
            "--reference-rttm",
            str(reference_rttm),
            "--hypothesis-rttm",
            str(predictions[recording_id]),
            "--recording-id",
            recording_id,
            "--language",
            str(row["language"]),
            "--output",
            str(score_path),
            "--attempt-id",
            "1",
        ]
        started = dt.datetime.now(dt.timezone.utc).isoformat()
        journal(
            journal_path,
            {
                "recordingId": recording_id,
                "status": "started",
                "startedAt": started,
                "command": command,
            },
        )
        completed = subprocess.run(command, text=True, capture_output=True)
        journal(
            journal_path,
            {
                "recordingId": recording_id,
                "status": "succeeded" if completed.returncode == 0 else "failed",
                "startedAt": started,
                "endedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
                "returnCode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
        )
        if completed.returncode != 0:
            raise FinalScoringError(
                f"scorer failed for {recording_id}: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        score_paths.append(score_path)

    scripts = Path(__file__).resolve().parent
    runs = output / "runs.jsonl"
    assemble_command = [
        sys.executable,
        str(scripts / "assemble_score_runs.py"),
    ]
    for score_path in score_paths:
        assemble_command.extend(("--input", str(score_path)))
    assemble_command.extend(("--output", str(runs)))
    subprocess.run(assemble_command, check=True)
    gate_path = output / "GATE.json"
    subprocess.run(
        [
            sys.executable,
            str(scripts / "evaluate_bilingual_gate.py"),
            "--acceptance",
            str(acceptance),
            "--runs",
            str(runs),
            "--output",
            str(gate_path),
        ],
        check=True,
    )
    gate = json.loads(gate_path.read_text())
    completion = {
        "schemaVersion": 1,
        "experimentId": gate["experimentId"],
        "status": "passed" if gate["passed"] else "failed",
        "attemptId": "1",
        "modelBundleSHA256": sha256(model_bundle),
        "recipeSHA256": sha256(recipe),
        "inferenceManifestSHA256": sha256(
            inference_corpus / "inference_manifest.jsonl"
        ),
        "referenceManifestSHA256": sha256(reference_manifest),
        "preparationFreezeSHA256": sha256(preparation_freeze),
        "gpuCompletionSHA256": sha256(
            gpu_output / "HOLDOUT_INFERENCE_COMPLETE.json"
        ),
        "runsSHA256": sha256(runs),
        "gateSHA256": sha256(gate_path),
        "minimumAcrossAllRecordings": gate["minimumAcrossAllRecordings"],
        "requiredExclusiveMinimum": gate["requiredExclusiveMinimum"],
        "passed": gate["passed"],
    }
    (output / "FINAL_SCORE_COMPLETE.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(completion, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (
        FinalScoringError,
        HoldoutContractError,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(str(error)) from error
