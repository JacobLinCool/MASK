#!/usr/bin/env python3
"""Run the architecture-level EEND-VC development pipeline on one GPU."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


class PipelineError(RuntimeError):
    pass


RUNTIME_DISTRIBUTIONS = {
    "pytorch": "torch",
    "transformers": "transformers",
    "huggingfaceHub": "huggingface-hub",
    "safetensors": "safetensors",
    "numpy": "numpy",
    "scipy": "scipy",
}
MINIMUM_GPU_MEMORY_BYTES = 45 * 1024**3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_file(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise PipelineError(f"{label} does not exist: {path}")
    return path


def validate_runtime_environment(recipe: dict[str, object]) -> dict[str, object]:
    dependencies = recipe.get("dependencies")
    if not isinstance(dependencies, dict):
        raise PipelineError("recipe is missing its runtime dependency contract")
    expected_python = str(dependencies.get("python", ""))
    observed_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if observed_python != expected_python:
        raise PipelineError(
            f"runtime requires Python {expected_python}, found {observed_python}"
        )
    versions: dict[str, str] = {}
    for recipe_key, distribution in RUNTIME_DISTRIBUTIONS.items():
        expected = dependencies.get(recipe_key)
        if not isinstance(expected, str) or not expected:
            raise PipelineError(f"recipe is missing dependency version {recipe_key}")
        try:
            observed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as error:
            raise PipelineError(
                f"runtime dependency is not installed: {distribution}"
            ) from error
        comparable = observed.split("+", maxsplit=1)[0]
        if comparable != expected:
            raise PipelineError(
                f"runtime requires {distribution} {expected}, found {observed}"
            )
        versions[distribution] = observed

    import torch

    if not torch.cuda.is_available():
        raise PipelineError("development training requires CUDA")
    properties = torch.cuda.get_device_properties(0)
    if properties.total_memory < MINIMUM_GPU_MEMORY_BYTES:
        raise PipelineError(
            "development training requires at least 45 GiB of GPU memory"
        )
    if not torch.cuda.is_bf16_supported():
        raise PipelineError("development training requires native bfloat16 support")
    return {
        "python": sys.version,
        "distributions": versions,
        "gpu": {
            "name": properties.name,
            "totalMemoryBytes": properties.total_memory,
            "nativeBFloat16": True,
        },
    }


class Pipeline:
    def __init__(self, output: Path) -> None:
        self.output = output.resolve()
        if self.output.exists():
            raise PipelineError(f"output already exists: {self.output}")
        self.output.mkdir(parents=True)
        self.logs = self.output / "logs"
        self.logs.mkdir()
        self.journal = self.output / "STAGES.jsonl"

    def record(self, row: dict[str, object]) -> None:
        with self.journal.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def run(self, stage: str, command: list[str]) -> None:
        started = dt.datetime.now(dt.timezone.utc).isoformat()
        self.record({"stage": stage, "status": "started", "startedAt": started, "command": command})
        log_path = self.logs / f"{stage}.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            return_code = process.wait()
        ended = dt.datetime.now(dt.timezone.utc).isoformat()
        self.record(
            {
                "stage": stage,
                "status": "succeeded" if return_code == 0 else "failed",
                "startedAt": started,
                "endedAt": ended,
                "returnCode": return_code,
                "logPath": str(log_path),
                "logSHA256": sha256(log_path),
            }
        )
        if return_code != 0:
            raise PipelineError(f"stage failed: {stage}")


def validate_corpus_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        raise PipelineError("development corpus is empty")
    if any(row.get("split") not in {"train", "development"} for row in rows):
        raise PipelineError("development corpus contains an ineligible split")
    ids = [str(row.get("recording_id", "")) for row in rows]
    if any(not recording_id for recording_id in ids) or len(ids) != len(set(ids)):
        raise PipelineError("development corpus recording IDs are invalid")
    ami_train = [
        row
        for row in rows
        if row["split"] == "train"
        and str(row["recording_id"]).startswith("ami-")
    ]
    ami_development = [
        row
        for row in rows
        if row["split"] == "development"
        and str(row["recording_id"]).startswith("ami-")
    ]
    if len(ami_train) != 96 or len(ami_development) != 20:
        raise PipelineError(
            "expanded corpus requires exactly 96 usable AMI SDM train and "
            "20 AMI development meetings"
        )
    libricss = [
        row
        for row in rows
        if row["split"] == "train"
        and str(row["recording_id"]).startswith("libricss-")
    ]
    if len(libricss) < 60:
        raise PipelineError("expanded corpus requires the complete LibriCSS training set")
    aishell_train = [
        row
        for row in rows
        if row["split"] == "train"
        and str(row["recording_id"]).startswith("aishell4-")
    ]
    rooms = {
        room
        for room in ("r003", "r004")
        if any(room in str(row["recording_id"]).lower() for row in aishell_train)
    }
    if len(aishell_train) < 4 or rooms != {"r003", "r004"}:
        raise PipelineError(
            "expanded corpus requires all eligible AISHELL-4 R003/R004 training sessions"
        )
    development_by_language = {
        language: [
            row
            for row in rows
            if row["split"] == "development" and row.get("language") == language
        ]
        for language in ("en", "zh")
    }
    if any(len(language_rows) < 2 for language_rows in development_by_language.values()):
        raise PipelineError("expanded corpus requires at least two development recordings per language")
    return {
        "recordingCount": len(rows),
        "trainingRecordingCount": sum(row["split"] == "train" for row in rows),
        "developmentRecordingCount": sum(
            row["split"] == "development" for row in rows
        ),
        "developmentByLanguage": {
            language: len(language_rows)
            for language, language_rows in development_by_language.items()
        },
        "amiTrainingMeetingCount": len(ami_train),
        "amiDevelopmentMeetingCount": len(ami_development),
        "libriCSSTrainingRecordingCount": len(libricss),
        "aishellTrainingRecordingCount": len(aishell_train),
    }


def rttm_speaker_count(path: Path) -> int:
    speakers: set[str] = set()
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 10 or fields[0] != "SPEAKER":
            raise PipelineError(f"{path}:{line_number}: invalid RTTM")
        speakers.add(fields[7])
    if not speakers:
        raise PipelineError(f"{path}: RTTM contains no speakers")
    return len(speakers)


def validate_development_bundle(
    bundle: Path,
) -> tuple[Path, dict[str, object], dict[str, object]]:
    corpus = require_file(bundle / "corpus.jsonl", "portable corpus")
    freeze_path = require_file(bundle / "BUNDLE_FREEZE.json", "bundle freeze")
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("schemaVersion") != 2:
        raise PipelineError("development corpus requires bundle freeze schema 2")
    if freeze.get("includedSplits") != ["development", "train"]:
        raise PipelineError("development corpus must contain exactly train and development")
    if freeze.get("containsHoldout") is not False:
        raise PipelineError("development corpus must not contain holdout data")
    rows = [
        json.loads(line) for line in corpus.read_text().splitlines() if line.strip()
    ]
    summary = validate_corpus_rows(rows)
    if freeze.get("recordingCount") != len(rows):
        raise PipelineError("bundle freeze recording count does not match corpus")
    five_plus_languages: set[str] = set()
    for row in rows:
        if row["split"] != "development":
            continue
        rttm = bundle / str(row["rttm_path"])
        if rttm_speaker_count(require_file(rttm, "development RTTM")) >= 5:
            five_plus_languages.add(str(row["language"]))
    if five_plus_languages != {"en", "zh"}:
        raise PipelineError(
            "development corpus requires a real five-plus-speaker recording per language"
        )
    summary["fivePlusSpeakerDevelopmentLanguages"] = sorted(five_plus_languages)
    return corpus, freeze, summary


def select_development_candidate(
    rows: list[dict[str, object]],
) -> dict[str, object]:
    if not rows:
        raise PipelineError("no scored development candidates")
    epochs = [int(row["globalEpoch"]) for row in rows]
    if len(epochs) != len(set(epochs)):
        raise PipelineError("development candidates contain duplicate epochs")
    for row in rows:
        score = float(row["minimumDevelopmentAttributionAccuracy"])
        loss = float(row["developmentLoss"])
        if not 0 <= score <= 1 or not math.isfinite(loss):
            raise PipelineError("development candidate has an invalid score or loss")
    return max(
        rows,
        key=lambda row: (
            float(row["minimumDevelopmentAttributionAccuracy"]),
            -float(row["developmentLoss"]),
            -int(row["globalEpoch"]),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--corpus-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wavlm-model-id", default="microsoft/wavlm-base-plus")
    parser.add_argument("--wavlm-revision", required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()

    experiment = arguments.experiment_root.resolve()
    scripts = experiment / "scripts"
    recipe = require_file(
        experiment / "configs" / "global_memory_eend_vc_recipe.json", "recipe"
    )
    recipe_data = json.loads(recipe.read_text())
    expected_wavlm_revision = recipe_data["dependencies"]["wavlm"]["revision"]
    if arguments.wavlm_revision != expected_wavlm_revision:
        raise PipelineError(
            f"WavLM revision must match recipe: {expected_wavlm_revision}"
        )
    runtime_environment = validate_runtime_environment(recipe_data)
    corpus, bundle_freeze, corpus_summary = validate_development_bundle(
        arguments.corpus_bundle.resolve()
    )
    prepare_corpus = require_file(scripts / "prepare_corpus.py", "corpus preparer")
    prepare_eend = require_file(
        scripts / "prepare_global_memory_eend_vc.py", "EEND-VC preparer"
    )
    train_local = require_file(
        scripts / "train_global_memory_eend_vc.py", "local EEND trainer"
    )
    cache_features = require_file(
        scripts / "cache_global_memory_features.py", "feature cacher"
    )
    train_global = require_file(
        scripts / "train_global_speaker_memory.py", "global memory trainer"
    )
    infer = require_file(
        scripts / "infer_global_memory_eend_vc.py", "global memory inference"
    )
    score_attribution = require_file(
        scripts / "score_attribution_predictions.py",
        "development checkpoint scorer",
    )
    export_bundle = require_file(
        scripts / "export_global_memory_bundle.py", "model bundle exporter"
    )

    pipeline = Pipeline(arguments.output)
    output = pipeline.output
    prepared = output / "prepared"
    eend_data = output / "eend_data"
    local_experiment = output / "local_experiment"
    train_cache = output / "train_cache"
    development_training_cache = output / "development_training_cache"
    global_experiment = output / "global_experiment"
    development_inference_cache = output / "development_inference_cache"
    candidate_inference_root = output / "candidate_inference"
    candidate_score_root = output / "candidate_scores"
    development_inference = output / "development_inference"
    model_bundle = output / "mask_global_memory_eend_vc_v1.tar"
    environment = {
        "schemaVersion": 1,
        "architectureId": "mask_global_memory_eend_vc_v1",
        "startedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runtime": runtime_environment,
        "platform": platform.platform(),
        "recipeSHA256": sha256(recipe),
        "portableCorpusSHA256": sha256(corpus),
        "bundleFreezeSHA256": sha256(arguments.corpus_bundle.resolve() / "BUNDLE_FREEZE.json"),
        "bundleRecordCount": bundle_freeze["recordingCount"],
        "corpusSummary": corpus_summary,
        "wavlmModelId": arguments.wavlm_model_id,
        "wavlmRevision": arguments.wavlm_revision,
    }
    (output / "ENVIRONMENT.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n"
    )

    pipeline.run(
        "prepare_corpus",
        [
            sys.executable,
            str(prepare_corpus),
            "--corpus",
            str(corpus),
            "--output",
            str(prepared),
            "--scope",
            "development-only",
        ],
    )
    pipeline.run(
        "prepare_eend_vc_labels",
        [
            sys.executable,
            str(prepare_eend),
            "--corpus",
            str(corpus),
            "--output",
            str(eend_data),
            "--scope",
            "development-only",
        ],
    )
    pipeline.run(
        "train_local_eend",
        [
            sys.executable,
            str(train_local),
            "--recipe",
            str(recipe),
            "train-local",
            "--train-manifest",
            str(eend_data / "local_train_windows.jsonl"),
            "--development-manifest",
            str(eend_data / "local_development_windows.jsonl"),
            "--output",
            str(local_experiment),
            "--wavlm-model-id",
            arguments.wavlm_model_id,
            "--wavlm-revision",
            arguments.wavlm_revision,
            "--workers",
            str(arguments.workers),
        ],
    )
    for stage, manifest, cache in (
        ("cache_train_features", prepared / "train_manifest.jsonl", train_cache),
        (
            "cache_development_training_features",
            prepared / "development_manifest.jsonl",
            development_training_cache,
        ),
    ):
        pipeline.run(
            stage,
            [
                sys.executable,
                str(cache_features),
                "--manifest",
                str(manifest),
                "--local-checkpoint",
                str(local_experiment / "best.pt"),
                "--output",
                str(cache),
                "--mode",
                "training",
            ],
        )
    pipeline.run(
        "train_global_memory",
        [
            sys.executable,
            str(train_global),
            "--recipe",
            str(recipe),
            "--train-manifest",
            str(eend_data / "global_train_curriculum.jsonl"),
            "--development-manifest",
            str(eend_data / "global_development_curriculum.jsonl"),
            "--train-cache",
            str(train_cache),
            "--development-cache",
            str(development_training_cache),
            "--output",
            str(global_experiment),
            "--workers",
            str(max(0, arguments.workers // 2)),
        ],
    )
    pipeline.run(
        "cache_development_inference_features",
        [
            sys.executable,
            str(cache_features),
            "--manifest",
            str(prepared / "development_inference_manifest.jsonl"),
            "--local-checkpoint",
            str(local_experiment / "best.pt"),
            "--output",
            str(development_inference_cache),
            "--mode",
            "inference",
        ],
    )
    candidate_index_path = require_file(
        global_experiment / "CANDIDATES.json", "global candidate index"
    )
    candidate_index = json.loads(candidate_index_path.read_text())
    candidate_rows = candidate_index.get("candidates", [])
    if not candidate_rows:
        raise PipelineError("global trainer emitted no selection candidates")
    selection_rows: list[dict[str, object]] = []
    for candidate in candidate_rows:
        epoch = int(candidate["globalEpoch"])
        checkpoint = require_file(
            global_experiment / str(candidate["path"]),
            f"global candidate epoch {epoch}",
        )
        if sha256(checkpoint) != candidate["sha256"]:
            raise PipelineError(f"global candidate epoch {epoch} hash mismatch")
        predictions = candidate_inference_root / f"epoch-{epoch:03d}"
        score_path = candidate_score_root / f"epoch-{epoch:03d}.json"
        pipeline.run(
            f"infer_candidate_{epoch:03d}",
            [
                sys.executable,
                str(infer),
                "--cache-directory",
                str(development_inference_cache),
                "--global-checkpoint",
                str(checkpoint),
                "--output",
                str(predictions),
            ],
        )
        pipeline.run(
            f"score_candidate_{epoch:03d}",
            [
                sys.executable,
                str(score_attribution),
                "--inference-manifest",
                str(prepared / "development_inference_manifest.jsonl"),
                "--reference-manifest",
                str(prepared / "development_reference_manifest.jsonl"),
                "--predictions",
                str(predictions),
                "--output",
                str(score_path),
            ],
        )
        score = json.loads(score_path.read_text())
        selection_rows.append(
            {
                **candidate,
                "minimumDevelopmentAttributionAccuracy": score[
                    "minimumRecordingScore"
                ],
                "scorePath": str(score_path),
                "scoreSHA256": sha256(score_path),
            }
        )
    selected = select_development_candidate(selection_rows)
    selected_source = global_experiment / str(selected["path"])
    selected_checkpoint = global_experiment / "selected.pt"
    shutil.copyfile(selected_source, selected_checkpoint)
    if sha256(selected_checkpoint) != selected["sha256"]:
        raise PipelineError("selected checkpoint copy changed content")
    selection_evidence = {
        "schemaVersion": 1,
        "architectureId": recipe_data["architectureId"],
        "selectionMetric": "maximum-minimum-development-attribution-accuracy",
        "tieBreakers": ["minimum-development-loss", "earliest-global-epoch"],
        "candidateCount": len(selection_rows),
        "selected": selected,
        "candidates": selection_rows,
    }
    (global_experiment / "SELECTION.json").write_text(
        json.dumps(selection_evidence, indent=2, sort_keys=True) + "\n"
    )
    pipeline.run(
        "export_model_bundle",
        [
            sys.executable,
            str(export_bundle),
            "--local-checkpoint",
            str(local_experiment / "best.pt"),
            "--global-checkpoint",
            str(selected_checkpoint),
            "--recipe",
            str(recipe),
            "--output",
            str(model_bundle),
        ],
    )
    pipeline.run(
        "infer_development",
        [
            sys.executable,
            str(infer),
            "--cache-directory",
            str(development_inference_cache),
            "--global-checkpoint",
            str(selected_checkpoint),
            "--output",
            str(development_inference),
        ],
    )
    predictions = sorted(development_inference.glob("*.rttm"))
    expected_predictions = int(corpus_summary["developmentRecordingCount"])
    if len(predictions) != expected_predictions:
        raise PipelineError(
            f"expected {expected_predictions} development RTTMs, found {len(predictions)}"
        )
    selected_candidate_predictions = candidate_inference_root / (
        f"epoch-{int(selected['globalEpoch']):03d}"
    )
    for prediction in predictions:
        candidate_prediction = require_file(
            selected_candidate_predictions / prediction.name,
            f"selected candidate prediction {prediction.name}",
        )
        if sha256(prediction) != sha256(candidate_prediction):
            raise PipelineError(
                f"final inference is not deterministic for {prediction.name}"
            )
    completion = {
        "schemaVersion": 1,
        "status": "development_inference_complete_holdout_untouched",
        "architectureId": "mask_global_memory_eend_vc_v1",
        "completedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "localCheckpointPath": str(local_experiment / "best.pt"),
        "localCheckpointSHA256": sha256(local_experiment / "best.pt"),
        "globalCheckpointPath": str(selected_checkpoint),
        "globalCheckpointSHA256": sha256(selected_checkpoint),
        "globalSelectionPath": str(global_experiment / "SELECTION.json"),
        "globalSelectionSHA256": sha256(global_experiment / "SELECTION.json"),
        "minimumDevelopmentAttributionAccuracy": selected[
            "minimumDevelopmentAttributionAccuracy"
        ],
        "modelBundlePath": str(model_bundle),
        "modelBundleSHA256": sha256(model_bundle),
        "recipeSHA256": sha256(recipe),
        "predictionRTTMs": [
            {"path": str(path), "sha256": sha256(path)} for path in predictions
        ],
    }
    (output / "DEVELOPMENT_COMPLETE.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    try:
        main()
    except (PipelineError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
