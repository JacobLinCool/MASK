#!/usr/bin/env python3
"""Frozen, reference-free contract for the six final holdout recordings."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tarfile
import wave
from collections import Counter
from pathlib import Path, PurePosixPath


ARCHITECTURE_ID = "mask_global_memory_eend_vc_v1"
REQUIRED_DURATION_SECONDS = 3600.0
REQUIRED_FRAME_COUNT = 57_600_000
REQUIRED_RECORDINGS_PER_LANGUAGE = 3
REQUIRED_LANGUAGES = frozenset({"en", "zh"})
MODEL_MEMBERS = frozenset(
    {"MODEL_FREEZE.json", "global.pt", "local.pt", "recipe.json"}
)
MANIFEST_FIELDS = frozenset(
    {
        "audio_filepath",
        "duration",
        "label",
        "language",
        "offset",
        "recording_id",
        "text",
    }
)
SAFE_RECORDING_ID = re.compile(r"^[A-Za-z0-9._-]+$")
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class HoldoutContractError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stream_sha256(handle: object) -> str:
    digest = hashlib.sha256()
    while True:
        block = handle.read(1024 * 1024)
        if not block:
            return digest.hexdigest()
        digest.update(block)


def canonical_jsonl(rows: list[dict[str, object]]) -> bytes:
    return (
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        )
    ).encode()


def validate_wav(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as source:
            properties = (
                source.getnchannels(),
                source.getsampwidth(),
                source.getframerate(),
                source.getcomptype(),
            )
            if properties != (1, 2, 16000, "NONE"):
                raise HoldoutContractError(
                    f"{path}: expected mono 16 kHz signed-16 PCM WAV, got {properties}"
                )
            if source.getnframes() != REQUIRED_FRAME_COUNT:
                raise HoldoutContractError(
                    f"{path}: expected exactly {REQUIRED_FRAME_COUNT} frames, "
                    f"found {source.getnframes()}"
                )
            return source.getnframes() / source.getframerate()
    except (wave.Error, EOFError) as error:
        raise HoldoutContractError(f"{path}: invalid WAV: {error}") from error


def _resolve_audio(
    row: dict[str, object],
    manifest: Path,
    *,
    require_relative: bool,
) -> Path:
    raw = row["audio_filepath"]
    if not isinstance(raw, str) or not raw:
        raise HoldoutContractError("audio_filepath must be a non-empty path")
    relative = Path(raw)
    if require_relative and relative.is_absolute():
        raise HoldoutContractError("frozen inference audio paths must be relative")
    if any(part == ".." for part in relative.parts):
        raise HoldoutContractError("inference audio path must not traverse parents")
    audio = relative if relative.is_absolute() else manifest.parent / relative
    audio = audio.resolve()
    if not audio.is_file():
        raise HoldoutContractError(f"inference audio does not exist: {audio}")
    return audio


def validate_manifest(
    manifest: Path,
    *,
    require_relative_audio: bool,
) -> tuple[list[dict[str, object]], list[Path]]:
    manifest = manifest.resolve()
    if not manifest.is_file():
        raise HoldoutContractError(f"inference manifest does not exist: {manifest}")
    raw_rows = [
        json.loads(line)
        for line in manifest.read_text().splitlines()
        if line.strip()
    ]
    if len(raw_rows) != len(REQUIRED_LANGUAGES) * REQUIRED_RECORDINGS_PER_LANGUAGE:
        raise HoldoutContractError("final inference manifest must contain exactly six rows")

    rows: list[dict[str, object]] = []
    audio_paths: list[Path] = []
    seen_ids: set[str] = set()
    seen_audio: set[Path] = set()
    languages: Counter[str] = Counter()
    for line_number, raw in enumerate(raw_rows, start=1):
        if not isinstance(raw, dict):
            raise HoldoutContractError(
                f"inference manifest line {line_number} must be an object"
            )
        observed_fields = frozenset(raw)
        if observed_fields != MANIFEST_FIELDS:
            missing = sorted(MANIFEST_FIELDS - observed_fields)
            extra = sorted(observed_fields - MANIFEST_FIELDS)
            raise HoldoutContractError(
                f"inference manifest line {line_number} has non-contract fields; "
                f"missing={missing}, extra={extra}"
            )
        recording_id = raw["recording_id"]
        if (
            not isinstance(recording_id, str)
            or not SAFE_RECORDING_ID.fullmatch(recording_id)
            or recording_id in seen_ids
        ):
            raise HoldoutContractError(
                f"inference manifest line {line_number} has invalid recording_id"
            )
        language = raw["language"]
        if language not in REQUIRED_LANGUAGES:
            raise HoldoutContractError(
                f"inference manifest line {line_number} has invalid language"
            )
        duration = raw["duration"]
        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not math.isclose(
                float(duration), REQUIRED_DURATION_SECONDS, abs_tol=1e-9
            )
        ):
            raise HoldoutContractError(
                f"{recording_id}: duration must be exactly 3600 seconds"
            )
        if raw["offset"] != 0 or raw["label"] != "infer" or raw["text"] != "-":
            raise HoldoutContractError(
                f"{recording_id}: inference control fields are not frozen"
            )
        audio = _resolve_audio(
            raw, manifest, require_relative=require_relative_audio
        )
        if audio in seen_audio:
            raise HoldoutContractError("inference manifest reuses an audio file")
        observed_duration = validate_wav(audio)
        if not math.isclose(
            observed_duration, REQUIRED_DURATION_SECONDS, abs_tol=1e-9
        ):
            raise HoldoutContractError(f"{recording_id}: WAV duration is not one hour")

        seen_ids.add(recording_id)
        seen_audio.add(audio)
        languages[str(language)] += 1
        rows.append(
            {
                "recording_id": recording_id,
                "language": language,
                "audio_filepath": raw["audio_filepath"],
                "offset": 0,
                "duration": REQUIRED_DURATION_SECONDS,
                "label": "infer",
                "text": "-",
            }
        )
        audio_paths.append(audio)

    expected_languages = Counter(
        {language: REQUIRED_RECORDINGS_PER_LANGUAGE for language in REQUIRED_LANGUAGES}
    )
    if languages != expected_languages:
        raise HoldoutContractError(
            "final inference manifest requires exactly three en and three zh recordings"
        )
    return rows, audio_paths


def validate_inference_corpus(
    directory: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    directory = directory.resolve()
    if not directory.is_dir() or directory.is_symlink():
        raise HoldoutContractError(
            f"inference corpus is not a regular directory: {directory}"
        )
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise HoldoutContractError(f"inference corpus contains symlink: {path}")
    manifest = directory / "inference_manifest.jsonl"
    freeze_path = directory / "INFERENCE_FREEZE.json"
    rows, audio_paths = validate_manifest(
        manifest, require_relative_audio=True
    )
    freeze = json.loads(freeze_path.read_text())
    required_freeze_fields = {
        "architectureId",
        "containsReferenceMetadata",
        "containsReferenceRTTM",
        "recordingCount",
        "records",
        "referenceAvailableAtInference",
        "schemaVersion",
        "sourceManifestSHA256",
        "portableManifestSHA256",
    }
    if set(freeze) != required_freeze_fields:
        raise HoldoutContractError("inference freeze fields do not match schema 1")
    if (
        freeze["schemaVersion"] != 1
        or freeze["architectureId"] != ARCHITECTURE_ID
        or freeze["recordingCount"] != 6
        or freeze["containsReferenceMetadata"] is not False
        or freeze["containsReferenceRTTM"] is not False
        or freeze["referenceAvailableAtInference"] is not False
    ):
        raise HoldoutContractError("inference freeze violates the reference-free contract")
    if freeze["portableManifestSHA256"] != sha256(manifest):
        raise HoldoutContractError("portable inference manifest hash mismatch")
    if not isinstance(freeze["sourceManifestSHA256"], str) or not HEX_SHA256.fullmatch(
        freeze["sourceManifestSHA256"]
    ):
        raise HoldoutContractError("source inference manifest hash is invalid")

    records = freeze["records"]
    if not isinstance(records, list) or len(records) != len(rows):
        raise HoldoutContractError("inference freeze record inventory is invalid")
    records_by_id: dict[str, dict[str, object]] = {}
    required_record_fields = {
        "audioByteCount",
        "audioPath",
        "audioSHA256",
        "durationSeconds",
        "language",
        "recordingId",
    }
    for record in records:
        if not isinstance(record, dict) or set(record) != required_record_fields:
            raise HoldoutContractError("inference freeze record fields are invalid")
        recording_id = record["recordingId"]
        if not isinstance(recording_id, str) or recording_id in records_by_id:
            raise HoldoutContractError("inference freeze has duplicate recording IDs")
        records_by_id[recording_id] = record

    expected_files = {
        Path("INFERENCE_FREEZE.json"),
        Path("inference_manifest.jsonl"),
    }
    for row, audio in zip(rows, audio_paths, strict=True):
        recording_id = str(row["recording_id"])
        record = records_by_id.get(recording_id)
        if record is None:
            raise HoldoutContractError(
                f"inference freeze omits recording {recording_id}"
            )
        relative_audio = Path(str(row["audio_filepath"]))
        expected_files.add(relative_audio)
        if (
            record["audioPath"] != relative_audio.as_posix()
            or record["language"] != row["language"]
            or record["durationSeconds"] != REQUIRED_DURATION_SECONDS
            or record["audioByteCount"] != audio.stat().st_size
            or record["audioSHA256"] != sha256(audio)
        ):
            raise HoldoutContractError(
                f"inference freeze does not match audio {recording_id}"
            )
    observed_files = {
        path.relative_to(directory)
        for path in directory.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise HoldoutContractError(
            "inference corpus contains missing or untracked files"
        )
    observed_directories = {
        path.relative_to(directory)
        for path in directory.rglob("*")
        if path.is_dir()
    }
    if observed_directories != {Path("audio")}:
        raise HoldoutContractError("inference corpus has an unexpected directory layout")
    return rows, freeze


def validate_recipe(recipe: dict[str, object]) -> None:
    inference = recipe.get("inference")
    if not isinstance(inference, dict):
        raise HoldoutContractError("model recipe has no inference contract")
    if (
        recipe.get("schemaVersion") != 1
        or recipe.get("architectureId") != ARCHITECTURE_ID
        or inference.get("oracleVAD") is not False
        or inference.get("oracleSpeakerCount") is not False
        or inference.get("referenceRTTM") is not False
        or inference.get("transcriptSpeakerLabels") is not False
        or inference.get("perRecordingOrLanguageParameterSearch") is not False
        or inference.get("retry") is not False
        or inference.get("decode") != "categorical-argmax"
    ):
        raise HoldoutContractError("model recipe violates frozen categorical inference")


def _tar_member_sha256(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    source = archive.extractfile(member)
    if source is None:
        raise HoldoutContractError(f"cannot read model member {member.name}")
    with source:
        return stream_sha256(source)


def _read_tar_json(
    archive: tarfile.TarFile, member: tarfile.TarInfo
) -> dict[str, object]:
    source = archive.extractfile(member)
    if source is None:
        raise HoldoutContractError(f"cannot read model member {member.name}")
    with source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise HoldoutContractError(f"model member {member.name} is not an object")
    return value


def validate_model_bundle(
    bundle: Path,
    expected_recipe: Path,
) -> dict[str, object]:
    bundle = bundle.resolve()
    expected_recipe = expected_recipe.resolve()
    if not bundle.is_file() or bundle.suffix != ".tar":
        raise HoldoutContractError("frozen model bundle must be a regular .tar file")
    expected_recipe_hash = sha256(expected_recipe)
    try:
        with tarfile.open(bundle, mode="r:") as archive:
            members = archive.getmembers()
            names = [member.name for member in members]
            if len(names) != len(set(names)) or frozenset(names) != MODEL_MEMBERS:
                raise HoldoutContractError(
                    "model bundle must contain exactly the four frozen members"
                )
            if any(
                not member.isfile()
                or PurePosixPath(member.name).is_absolute()
                or ".." in PurePosixPath(member.name).parts
                for member in members
            ):
                raise HoldoutContractError("model bundle contains an unsafe member")
            by_name = {member.name: member for member in members}
            freeze = _read_tar_json(archive, by_name["MODEL_FREEZE.json"])
            recipe = _read_tar_json(archive, by_name["recipe.json"])
            validate_recipe(recipe)
            if _tar_member_sha256(
                archive, by_name["recipe.json"]
            ) != expected_recipe_hash:
                raise HoldoutContractError(
                    "model recipe differs from the frozen experiment recipe"
                )
            required_freeze_fields = {
                "architectureId",
                "decode",
                "fixedPassCount",
                "globalCheckpointSHA256",
                "localCheckpointSHA256",
                "recipeSHA256",
                "schemaVersion",
                "wavlmModelId",
                "wavlmRevision",
            }
            if set(freeze) != required_freeze_fields:
                raise HoldoutContractError("model freeze fields do not match schema 1")
            if (
                freeze["schemaVersion"] != 1
                or freeze["architectureId"] != ARCHITECTURE_ID
                or freeze["recipeSHA256"] != expected_recipe_hash
                or freeze["decode"] != "categorical-argmax"
                or freeze["fixedPassCount"] != 2
            ):
                raise HoldoutContractError("model freeze violates categorical inference")
            for member_name, freeze_field in (
                ("local.pt", "localCheckpointSHA256"),
                ("global.pt", "globalCheckpointSHA256"),
            ):
                if (
                    not isinstance(freeze[freeze_field], str)
                    or not HEX_SHA256.fullmatch(str(freeze[freeze_field]))
                    or _tar_member_sha256(archive, by_name[member_name])
                    != freeze[freeze_field]
                ):
                    raise HoldoutContractError(
                        f"model member hash mismatch: {member_name}"
                    )
            return {
                "modelBundleSHA256": sha256(bundle),
                "recipeSHA256": expected_recipe_hash,
                "freeze": freeze,
                "members": {
                    name: {
                        "byteCount": by_name[name].size,
                        "sha256": _tar_member_sha256(archive, by_name[name]),
                    }
                    for name in sorted(MODEL_MEMBERS)
                },
            }
    except (tarfile.TarError, EOFError) as error:
        raise HoldoutContractError(f"invalid model bundle: {error}") from error
