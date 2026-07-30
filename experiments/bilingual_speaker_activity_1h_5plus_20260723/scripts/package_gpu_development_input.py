#!/usr/bin/env python3
"""Create a deterministic, holdout-free GPU development archive."""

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


ARCHITECTURE_ID = "mask_global_memory_eend_vc_v1"
EXPERIMENT_FILES = (
    "SPEC.md",
    "ARCHITECTURE_RESEARCH.md",
    "configs/acceptance.json",
    "configs/global_memory_eend_vc_recipe.json",
    "model/__init__.py",
    "model/architecture.py",
    "model/conformer.py",
    "model/dataset.py",
    "model/losses.py",
    "model/powerset.py",
    "model/timing.py",
    "scripts/cache_global_memory_features.py",
    "scripts/export_global_memory_bundle.py",
    "scripts/gpu_bootstrap.sh",
    "scripts/infer_global_memory_eend_vc.py",
    "scripts/prepare_corpus.py",
    "scripts/prepare_global_memory_eend_vc.py",
    "scripts/run_autonomous_gpu_development.py",
    "scripts/run_gpu_development.py",
    "scripts/score_attribution_predictions.py",
    "scripts/train_global_memory_eend_vc.py",
    "scripts/train_global_speaker_memory.py",
)


class PackagingError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def validate_corpus(bundle: Path) -> dict[str, object]:
    freeze_path = bundle / "BUNDLE_FREEZE.json"
    corpus_path = bundle / "corpus.jsonl"
    if not freeze_path.is_file() or not corpus_path.is_file():
        raise PackagingError("corpus bundle is missing its manifest or freeze")
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("schemaVersion") != 2:
        raise PackagingError("corpus bundle must use freeze schema 2")
    if freeze.get("includedSplits") != ["development", "train"]:
        raise PackagingError("GPU corpus must contain exactly development and train")
    if freeze.get("containsHoldout") is not False:
        raise PackagingError("GPU corpus claims to contain holdout data")
    rows = [json.loads(line) for line in corpus_path.read_text().splitlines() if line.strip()]
    if len(rows) != freeze.get("recordingCount"):
        raise PackagingError("corpus row count differs from freeze")
    if any(row.get("split") not in {"train", "development"} for row in rows):
        raise PackagingError("corpus manifest contains an ineligible split")
    if any(Path(str(row.get("audio_path", ""))).is_absolute() for row in rows):
        raise PackagingError("portable corpus contains an absolute audio path")
    if any(Path(str(row.get("rttm_path", ""))).is_absolute() for row in rows):
        raise PackagingError("portable corpus contains an absolute RTTM path")
    return freeze


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--corpus-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    arguments = parser.parse_args()

    experiment = arguments.experiment_root.resolve()
    corpus = arguments.corpus_bundle.resolve()
    output = arguments.output.resolve()
    manifest_output = arguments.manifest_output.resolve()
    if output.exists() or manifest_output.exists():
        raise PackagingError("archive output or manifest output already exists")
    if output.name.endswith(".tar.zst") is False:
        raise PackagingError("GPU archive must use the .tar.zst suffix")
    recipe = json.loads((experiment / "configs/global_memory_eend_vc_recipe.json").read_text())
    if recipe.get("architectureId") != ARCHITECTURE_ID:
        raise PackagingError("experiment recipe has wrong architecture")
    corpus_freeze = validate_corpus(corpus)

    files: list[tuple[str, Path, int]] = []
    for relative in EXPERIMENT_FILES:
        source = experiment / relative
        if not source.is_file():
            raise PackagingError(f"required experiment file is missing: {source}")
        mode = 0o755 if source.suffix == ".sh" else 0o644
        files.append((f"experiment/{relative}", source, mode))
    for source in sorted(path for path in corpus.rglob("*") if path.is_file()):
        relative = source.relative_to(corpus)
        if "holdout" in relative.as_posix().lower():
            raise PackagingError(f"holdout-named corpus file is forbidden: {relative}")
        files.append((f"corpus_bundle/{relative.as_posix()}", source, 0o644))
    files.sort(key=lambda item: item[0])
    inventory = [
        {
            "path": name,
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
        for name, source, _ in files
    ]
    input_freeze = {
        "schemaVersion": 1,
        "architectureId": ARCHITECTURE_ID,
        "purpose": "development-training-and-inference-only",
        "containsHoldoutAudio": False,
        "containsHoldoutReference": False,
        "includedSplits": ["development", "train"],
        "corpusBundleFreezeSHA256": sha256(corpus / "BUNDLE_FREEZE.json"),
        "portableCorpusManifestSHA256": sha256(corpus / "corpus.jsonl"),
        "recordingCount": corpus_freeze["recordingCount"],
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
    ) as error:
        raise SystemExit(str(error)) from error
