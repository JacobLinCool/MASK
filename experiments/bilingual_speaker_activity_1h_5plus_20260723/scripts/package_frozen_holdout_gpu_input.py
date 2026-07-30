#!/usr/bin/env python3
"""Create the only GPU input allowed for frozen holdout inference attempt 1."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from holdout_inference_contract import (
    ARCHITECTURE_ID,
    sha256,
    validate_inference_corpus,
    validate_model_bundle,
)


EXPERIMENT_FILES = (
    "SPEC.md",
    "configs/global_memory_eend_vc_recipe.json",
    "model/__init__.py",
    "model/architecture.py",
    "model/conformer.py",
    "model/dataset.py",
    "model/losses.py",
    "model/powerset.py",
    "model/timing.py",
    "scripts/cache_global_memory_features.py",
    "scripts/gpu_bootstrap.sh",
    "scripts/holdout_inference_contract.py",
    "scripts/infer_global_memory_eend_vc.py",
    "scripts/run_frozen_holdout_inference.py",
    "scripts/run_gpu_development.py",
)


class PackagingError(RuntimeError):
    pass


def normalized_info(name: str, size: int, mode: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = mode
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def add_file(archive: tarfile.TarFile, name: str, path: Path, mode: int) -> None:
    with path.open("rb") as source:
        archive.addfile(normalized_info(name, path.stat().st_size, mode), source)


def add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    archive.addfile(normalized_info(name, len(content), 0o644), io.BytesIO(content))


def build_file_inventory(
    experiment: Path,
    model_bundle: Path,
    inference_corpus: Path,
) -> list[tuple[str, Path, int]]:
    files: list[tuple[str, Path, int]] = []
    for relative in EXPERIMENT_FILES:
        source = experiment / relative
        if not source.is_file():
            raise PackagingError(f"required experiment file is missing: {source}")
        mode = 0o755 if source.suffix == ".sh" else 0o644
        files.append((f"experiment/{relative}", source, mode))
    files.append((f"model/{model_bundle.name}", model_bundle, 0o644))
    for source in inference_corpus.rglob("*"):
        if source.is_file():
            relative = source.relative_to(inference_corpus)
            files.append(
                (f"inference_corpus/{relative.as_posix()}", source, 0o644)
            )
    files.sort(key=lambda item: item[0])
    names = [name for name, _, _ in files]
    if len(names) != len(set(names)):
        raise PackagingError("GPU input contains duplicate archive paths")
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--model-bundle", type=Path, required=True)
    parser.add_argument("--inference-corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    arguments = parser.parse_args()

    experiment = arguments.experiment_root.resolve()
    model_bundle = arguments.model_bundle.resolve()
    inference_corpus = arguments.inference_corpus.resolve()
    output = arguments.output.resolve()
    manifest_output = arguments.manifest_output.resolve()
    if output.exists() or manifest_output.exists():
        raise PackagingError("archive output or manifest output already exists")
    if not output.name.endswith(".tar.zst"):
        raise PackagingError("GPU input archive must use the .tar.zst suffix")
    recipe = experiment / "configs/global_memory_eend_vc_recipe.json"
    rows, _ = validate_inference_corpus(inference_corpus)
    model_evidence = validate_model_bundle(model_bundle, recipe)
    files = build_file_inventory(experiment, model_bundle, inference_corpus)
    inventory = [
        {
            "path": name,
            "byteCount": source.stat().st_size,
            "sha256": sha256(source),
        }
        for name, source, _ in files
    ]
    input_freeze = {
        "schemaVersion": 1,
        "architectureId": ARCHITECTURE_ID,
        "purpose": "frozen-holdout-inference-attempt-1",
        "attemptId": "1",
        "recordingCount": len(rows),
        "modelBundlePath": f"model/{model_bundle.name}",
        "modelBundleSHA256": model_evidence["modelBundleSHA256"],
        "recipeSHA256": model_evidence["recipeSHA256"],
        "inferenceCorpusFreezeSHA256": sha256(
            inference_corpus / "INFERENCE_FREEZE.json"
        ),
        "inferenceManifestSHA256": sha256(
            inference_corpus / "inference_manifest.jsonl"
        ),
        "containsReferenceRTTM": False,
        "containsReferenceMetadata": False,
        "referenceAvailableAtInference": False,
        "files": inventory,
    }
    freeze_bytes = (json.dumps(input_freeze, indent=2, sort_keys=True) + "\n").encode()

    zstd_version = subprocess.run(
        ["zstd", "--version"], check=True, text=True, capture_output=True
    ).stdout.strip()
    if "v1.5.7" not in zstd_version:
        raise PackagingError(f"packaging requires zstd 1.5.7, got: {zstd_version}")

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        process = subprocess.Popen(
            ["zstd", "-q", "-10", "--threads=0", "-f", "-o", str(temporary)],
            stdin=subprocess.PIPE,
        )
        assert process.stdin is not None
        try:
            with tarfile.open(
                fileobj=process.stdin, mode="w|", format=tarfile.PAX_FORMAT
            ) as archive:
                add_bytes(archive, "INPUT_FREEZE.json", freeze_bytes)
                for name, source, mode in files:
                    add_file(archive, name, source, mode)
        finally:
            process.stdin.close()
        return_code = process.wait()
        if return_code != 0:
            raise PackagingError(f"zstd failed with exit code {return_code}")
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()

    manifest = {
        **{key: value for key, value in input_freeze.items() if key != "files"},
        "archiveFilename": output.name,
        "archiveByteCount": output.stat().st_size,
        "archiveSHA256": sha256(output),
        "compression": "zstd-1.5.7-level-10",
        "archiveFileCount": len(files) + 1,
        "inputFreezeSHA256": hashlib.sha256(freeze_bytes).hexdigest(),
    }
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (
        PackagingError,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(str(error)) from error
