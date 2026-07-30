#!/usr/bin/env python3
"""Run one reference-free inference attempt with one frozen model bundle."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

from holdout_inference_contract import (
    ARCHITECTURE_ID,
    MODEL_MEMBERS,
    HoldoutContractError,
    sha256,
    validate_inference_corpus,
    validate_model_bundle,
)
from run_gpu_development import (
    Pipeline,
    PipelineError,
    require_file,
    validate_runtime_environment,
)


class FrozenInferenceError(RuntimeError):
    pass


def extract_model_bundle(bundle: Path, destination: Path) -> None:
    if destination.exists():
        raise FrozenInferenceError(
            f"model extraction destination already exists: {destination}"
        )
    destination.mkdir(parents=True)
    try:
        with tarfile.open(bundle, mode="r:") as archive:
            by_name = {member.name: member for member in archive.getmembers()}
            if frozenset(by_name) != MODEL_MEMBERS:
                raise FrozenInferenceError("model member inventory changed after validation")
            for name in sorted(MODEL_MEMBERS):
                member = by_name[name]
                source = archive.extractfile(member)
                if source is None:
                    raise FrozenInferenceError(f"cannot extract model member {name}")
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{Path(name).name}.", dir=destination
                )
                os.close(descriptor)
                temporary = Path(temporary_name)
                try:
                    with source, temporary.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    os.replace(temporary, destination / name)
                finally:
                    if temporary.exists():
                        temporary.unlink()
    except BaseException:
        if destination.exists():
            shutil.rmtree(destination)
        raise


def validate_checkpoints(model_directory: Path, model_evidence: dict[str, object]) -> None:
    import torch

    freeze = model_evidence["freeze"]
    assert isinstance(freeze, dict)
    for label in ("local", "global"):
        path = model_directory / f"{label}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("architectureId") != ARCHITECTURE_ID
            or checkpoint.get("recipeSHA256") != freeze["recipeSHA256"]
            or not isinstance(checkpoint.get("model"), dict)
        ):
            raise FrozenInferenceError(
                f"{label} checkpoint violates the frozen architecture contract"
            )
    local = torch.load(
        model_directory / "local.pt", map_location="cpu", weights_only=True
    )
    if (
        local.get("wavlmModelId") != freeze["wavlmModelId"]
        or local.get("wavlmRevision") != freeze["wavlmRevision"]
    ):
        raise FrozenInferenceError("local checkpoint WavLM provenance mismatch")


def validate_cache_completion(
    cache_directory: Path,
    expected_rows: list[dict[str, object]],
    manifest: Path,
    local_checkpoint: Path,
) -> dict[str, object]:
    freeze_path = require_file(cache_directory / "CACHE_FREEZE.json", "cache freeze")
    freeze = json.loads(freeze_path.read_text())
    if (
        freeze.get("schemaVersion") != 1
        or freeze.get("architectureId") != ARCHITECTURE_ID
        or freeze.get("mode") != "inference"
        or freeze.get("sourceManifestSHA256") != sha256(manifest)
        or freeze.get("localCheckpointSHA256") != sha256(local_checkpoint)
    ):
        raise FrozenInferenceError("feature cache violates frozen inference provenance")
    records = freeze.get("recordings")
    if not isinstance(records, list):
        raise FrozenInferenceError("feature cache has no recording inventory")
    expected_ids = {str(row["recording_id"]) for row in expected_rows}
    observed_ids: set[str] = set()
    expected_files = {Path("CACHE_FREEZE.json")}
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("referenceIncluded") is not False
            or not isinstance(record.get("recordingId"), str)
            or not isinstance(record.get("path"), str)
            or not isinstance(record.get("sha256"), str)
        ):
            raise FrozenInferenceError("feature cache contains invalid evidence")
        recording_id = str(record["recordingId"])
        if recording_id in observed_ids:
            raise FrozenInferenceError("feature cache contains a duplicate recording")
        observed_ids.add(recording_id)
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise FrozenInferenceError("feature cache contains an unsafe path")
        cached = require_file(cache_directory / relative, "cached recording")
        if sha256(cached) != record["sha256"]:
            raise FrozenInferenceError(f"feature cache hash mismatch: {recording_id}")
        expected_files.add(relative)
    if observed_ids != expected_ids:
        raise FrozenInferenceError("feature cache recording inventory is incomplete")
    observed_files = {
        path.relative_to(cache_directory)
        for path in cache_directory.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise FrozenInferenceError("feature cache contains untracked files")
    return freeze


def validate_prediction_completion(
    prediction_directory: Path,
    expected_rows: list[dict[str, object]],
    global_checkpoint: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    completion_path = require_file(
        prediction_directory / "INFERENCE_COMPLETE.json", "inference completion"
    )
    completion = json.loads(completion_path.read_text())
    if (
        completion.get("schemaVersion") != 1
        or completion.get("architectureId") != ARCHITECTURE_ID
        or completion.get("decode") != "categorical-argmax"
        or "activityThreshold" in completion
        or completion.get("fixedPassCount") != 2
        or completion.get("globalCheckpointSHA256") != sha256(global_checkpoint)
    ):
        raise FrozenInferenceError("prediction completion violates frozen inference")
    records = completion.get("recordings")
    if not isinstance(records, list):
        raise FrozenInferenceError("prediction completion has no recording inventory")
    expected_ids = {str(row["recording_id"]) for row in expected_rows}
    observed_ids: set[str] = set()
    predictions: list[dict[str, object]] = []
    expected_files = {Path("INFERENCE_COMPLETE.json")}
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("referenceAvailableAtInference") is not False
            or not isinstance(record.get("recordingId"), str)
            or not isinstance(record.get("rttmPath"), str)
            or not isinstance(record.get("rttmSHA256"), str)
            or not isinstance(record.get("predictedSpeakerCount"), int)
        ):
            raise FrozenInferenceError("prediction completion contains invalid evidence")
        recording_id = str(record["recordingId"])
        if recording_id in observed_ids:
            raise FrozenInferenceError("prediction completion has duplicate recordings")
        observed_ids.add(recording_id)
        relative = Path(str(record["rttmPath"]))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix != ".rttm"
        ):
            raise FrozenInferenceError("prediction completion contains an unsafe path")
        prediction = require_file(
            prediction_directory / relative, "prediction RTTM"
        )
        if sha256(prediction) != record["rttmSHA256"]:
            raise FrozenInferenceError(f"prediction hash mismatch: {recording_id}")
        expected_files.add(relative)
        predictions.append(
            {
                "recordingId": recording_id,
                "predictedSpeakerCount": record["predictedSpeakerCount"],
                "path": str(prediction),
                "sha256": record["rttmSHA256"],
            }
        )
    if observed_ids != expected_ids:
        raise FrozenInferenceError("prediction recording inventory is incomplete")
    observed_files = {
        path.relative_to(prediction_directory)
        for path in prediction_directory.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise FrozenInferenceError("prediction directory contains untracked files")
    predictions.sort(key=lambda row: str(row["recordingId"]))
    return completion, predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--model-bundle", type=Path, required=True)
    parser.add_argument("--inference-corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    experiment = arguments.experiment_root.resolve()
    scripts = experiment / "scripts"
    recipe = require_file(
        experiment / "configs/global_memory_eend_vc_recipe.json", "recipe"
    )
    model_bundle = require_file(arguments.model_bundle, "frozen model bundle")
    inference_corpus = arguments.inference_corpus.resolve()
    rows, corpus_freeze = validate_inference_corpus(inference_corpus)
    model_evidence = validate_model_bundle(model_bundle, recipe)
    recipe_data = json.loads(recipe.read_text())
    runtime = validate_runtime_environment(recipe_data)

    pipeline = Pipeline(arguments.output)
    output = pipeline.output
    model_directory = output / "model"
    extract_model_bundle(model_bundle, model_directory)
    validate_checkpoints(model_directory, model_evidence)
    local_checkpoint = model_directory / "local.pt"
    global_checkpoint = model_directory / "global.pt"
    manifest = inference_corpus / "inference_manifest.jsonl"
    cache_directory = output / "inference_cache"
    prediction_directory = output / "predictions"

    environment = {
        "schemaVersion": 1,
        "architectureId": ARCHITECTURE_ID,
        "startedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "runtime": runtime,
        "modelBundleSHA256": model_evidence["modelBundleSHA256"],
        "recipeSHA256": model_evidence["recipeSHA256"],
        "inferenceCorpusFreezeSHA256": sha256(
            inference_corpus / "INFERENCE_FREEZE.json"
        ),
        "inferenceManifestSHA256": sha256(manifest),
        "referenceAvailableAtInference": False,
    }
    (output / "ENVIRONMENT.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n"
    )

    cache_script = require_file(
        scripts / "cache_global_memory_features.py", "feature cache script"
    )
    inference_script = require_file(
        scripts / "infer_global_memory_eend_vc.py", "inference script"
    )
    pipeline.run(
        "cache_reference_free_holdouts",
        [
            sys.executable,
            str(cache_script),
            "--manifest",
            str(manifest),
            "--local-checkpoint",
            str(local_checkpoint),
            "--output",
            str(cache_directory),
            "--mode",
            "inference",
        ],
    )
    cache_freeze = validate_cache_completion(
        cache_directory, rows, manifest, local_checkpoint
    )
    pipeline.run(
        "infer_frozen_holdouts_attempt_1",
        [
            sys.executable,
            str(inference_script),
            "--cache-directory",
            str(cache_directory),
            "--global-checkpoint",
            str(global_checkpoint),
            "--output",
            str(prediction_directory),
        ],
    )
    inference_completion, predictions = validate_prediction_completion(
        prediction_directory, rows, global_checkpoint
    )
    completion = {
        "schemaVersion": 1,
        "status": "frozen-holdout-inference-attempt-1-complete",
        "architectureId": ARCHITECTURE_ID,
        "completedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "attemptId": "1",
        "decode": "categorical-argmax",
        "modelBundleSHA256": model_evidence["modelBundleSHA256"],
        "recipeSHA256": model_evidence["recipeSHA256"],
        "inferenceCorpusFreezeSHA256": sha256(
            inference_corpus / "INFERENCE_FREEZE.json"
        ),
        "inferenceManifestSHA256": sha256(manifest),
        "cacheFreezeSHA256": sha256(cache_directory / "CACHE_FREEZE.json"),
        "inferenceCompletionSHA256": sha256(
            prediction_directory / "INFERENCE_COMPLETE.json"
        ),
        "recordingCount": len(rows),
        "referenceAvailableAtInference": False,
        "containsReferenceRTTM": False,
        "containsReferenceSpeakerCount": False,
        "corpusFreeze": corpus_freeze,
        "cacheMode": cache_freeze["mode"],
        "inferenceDecode": inference_completion["decode"],
        "predictions": predictions,
    }
    (output / "HOLDOUT_INFERENCE_COMPLETE.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    try:
        main()
    except (
        FrozenInferenceError,
        HoldoutContractError,
        PipelineError,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        tarfile.TarError,
    ) as error:
        raise SystemExit(str(error)) from error
