#!/usr/bin/env python3
"""Export one deterministic, scorer-hashable model bundle."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path

import torch


ARCHITECTURE_ID = "mask_global_memory_eend_vc_v1"


class ExportError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_info(name: str, size: int, mode: int = 0o644) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = mode
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def add_path(archive: tarfile.TarFile, name: str, path: Path) -> None:
    with path.open("rb") as source:
        archive.addfile(normalized_info(name, path.stat().st_size), source)


def add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    archive.addfile(normalized_info(name, len(content)), io.BytesIO(content))


def load_checkpoint(path: Path, label: str) -> dict[str, object]:
    if not path.is_file():
        raise ExportError(f"{label} checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architectureId") != ARCHITECTURE_ID:
        raise ExportError(f"{label} checkpoint has wrong architecture")
    if not isinstance(checkpoint.get("model"), dict):
        raise ExportError(f"{label} checkpoint has no model state")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-checkpoint", type=Path, required=True)
    parser.add_argument("--global-checkpoint", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    local_path = arguments.local_checkpoint.resolve()
    global_path = arguments.global_checkpoint.resolve()
    recipe_path = arguments.recipe.resolve()
    output = arguments.output.resolve()
    if output.exists():
        raise ExportError(f"output already exists: {output}")
    if output.suffix != ".tar":
        raise ExportError("model bundle must use the .tar extension")
    if not recipe_path.is_file():
        raise ExportError(f"recipe does not exist: {recipe_path}")
    recipe = json.loads(recipe_path.read_text())
    if recipe.get("architectureId") != ARCHITECTURE_ID:
        raise ExportError("recipe has wrong architecture")
    recipe_hash = sha256(recipe_path)
    local = load_checkpoint(local_path, "local")
    global_checkpoint = load_checkpoint(global_path, "global")
    if local.get("recipeSHA256") != recipe_hash:
        raise ExportError("local checkpoint recipe hash mismatch")
    if global_checkpoint.get("recipeSHA256") != recipe_hash:
        raise ExportError("global checkpoint recipe hash mismatch")
    wavlm = recipe["dependencies"]["wavlm"]
    if local.get("wavlmModelId") != wavlm["modelId"]:
        raise ExportError("local checkpoint WavLM model id mismatch")
    if local.get("wavlmRevision") != wavlm["revision"]:
        raise ExportError("local checkpoint WavLM revision mismatch")

    freeze = {
        "schemaVersion": 1,
        "architectureId": ARCHITECTURE_ID,
        "recipeSHA256": recipe_hash,
        "localCheckpointSHA256": sha256(local_path),
        "globalCheckpointSHA256": sha256(global_path),
        "wavlmModelId": wavlm["modelId"],
        "wavlmRevision": wavlm["revision"],
        "decode": recipe["inference"]["decode"],
        "fixedPassCount": recipe["resegmentation"]["fixedPassCount"],
    }
    freeze_bytes = (json.dumps(freeze, indent=2, sort_keys=True) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with tarfile.open(temporary, mode="w", format=tarfile.PAX_FORMAT) as archive:
            add_bytes(archive, "MODEL_FREEZE.json", freeze_bytes)
            add_path(archive, "global.pt", global_path)
            add_path(archive, "local.pt", local_path)
            add_path(archive, "recipe.json", recipe_path)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    evidence = {**freeze, "modelBundleSHA256": sha256(output)}
    evidence_path = output.with_suffix(output.suffix + ".json")
    evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evidence, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ExportError, OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
