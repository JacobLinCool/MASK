#!/usr/bin/env python3
"""Evaluate the non-averaged bilingual 97.5% acceptance gate."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


class GateError(ValueError):
    pass


def evaluate(acceptance_path: Path, runs_path: Path) -> dict[str, object]:
    acceptance = json.loads(acceptance_path.read_text())
    if acceptance.get("schemaVersion") != 1:
        raise GateError("unsupported acceptance schema")
    if (
        float(acceptance.get("frameStepSeconds", 0)) != 0.01
        or float(acceptance.get("collarSeconds", -1)) != 0.25
        or acceptance.get("ignoreReferenceOverlap") is not True
        or acceptance.get("oracleSpeakerCount") is not False
        or acceptance.get("referenceAvailableAtInference") is not False
        or acceptance.get("aggregation") != "minimum_recording_score"
        or int(acceptance.get("attemptsPerRecording", 0)) != 1
    ):
        raise GateError("acceptance metric protocol is not frozen")
    runs = [json.loads(line) for line in runs_path.read_text().splitlines() if line.strip()]
    if not runs:
        raise GateError("run table is empty")

    languages = set(acceptance["languages"])
    required_duration = float(acceptance["requiredDurationSeconds"])
    minimum_speakers = int(acceptance["minimumReferenceSpeakers"])
    required_count = int(acceptance["minimumHoldoutsPerLanguage"])
    boundary = float(acceptance["minimumExclusiveAccuracy"])
    metric = acceptance["metric"]
    seen_recordings: set[str] = set()
    architecture_ids: set[str] = set()
    model_hashes: set[str] = set()
    counts: Counter[str] = Counter()
    scores: dict[str, list[float]] = {language: [] for language in languages}

    for index, run in enumerate(runs, start=1):
        recording_id = run.get("recordingId")
        language = run.get("language")
        value = run.get("value")
        if not isinstance(recording_id, str) or not recording_id:
            raise GateError(f"run {index}: missing recordingId")
        if recording_id in seen_recordings:
            raise GateError(f"recording {recording_id} has multiple attempts")
        seen_recordings.add(recording_id)
        if language not in languages:
            raise GateError(f"run {index}: unexpected language {language}")
        if run.get("metric") != metric:
            raise GateError(f"run {index}: wrong metric")
        if run.get("attemptId") != "1":
            raise GateError(f"run {index}: only attempt 1 is eligible")
        if run.get("referenceAvailableAtInference") is not False:
            raise GateError(f"run {index}: reference leakage is not disproven")
        if abs(float(run.get("audioDurationSeconds", 0)) - required_duration) > 0.01:
            raise GateError(f"run {index}: duration is not 3600 seconds")
        if int(run.get("referenceSpeakerCount", 0)) < minimum_speakers:
            raise GateError(f"run {index}: fewer than five speakers")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise GateError(f"run {index}: invalid metric value")
        architecture_ids.add(str(run.get("architectureId", "")))
        model_hashes.add(str(run.get("modelSHA256", "")))
        counts[language] += 1
        scores[language].append(float(value))

    if len(architecture_ids) != 1 or "" in architecture_ids:
        raise GateError("all runs must use one non-empty architectureId")
    if len(model_hashes) != 1 or any(len(value) != 64 for value in model_hashes):
        raise GateError("all runs must use one valid frozen model SHA-256")
    for language in languages:
        if counts[language] < required_count:
            raise GateError(f"language {language} has fewer than {required_count} holdouts")

    minimum_by_language = {
        language: min(language_scores) for language, language_scores in sorted(scores.items())
    }
    global_minimum = min(minimum_by_language.values())
    return {
        "schemaVersion": 1,
        "experimentId": acceptance["experimentId"],
        "metric": metric,
        "architectureId": next(iter(architecture_ids)),
        "modelSHA256": next(iter(model_hashes)),
        "recordingCountByLanguage": dict(sorted(counts.items())),
        "minimumByLanguage": minimum_by_language,
        "minimumAcrossAllRecordings": global_minimum,
        "requiredExclusiveMinimum": boundary,
        "passed": global_minimum > boundary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error(f"output already exists: {arguments.output}")
    try:
        result = evaluate(arguments.acceptance, arguments.runs)
    except (GateError, OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        parser.error(str(error))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
