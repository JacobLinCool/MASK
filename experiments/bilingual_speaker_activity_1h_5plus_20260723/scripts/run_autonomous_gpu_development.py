#!/usr/bin/env python3
"""Run frozen GPU development without an interactive SSH control channel."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
from pathlib import Path, PurePosixPath


ARCHITECTURE_ID = "mask_global_memory_eend_vc_v1"
WAVLM_REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"
PUBLIC_EVIDENCE_PATHS = (
    "DEVELOPMENT_COMPLETE.json",
    "ENVIRONMENT.json",
    "STAGES.jsonl",
    "global_experiment/CANDIDATES.json",
    "global_experiment/COMPLETE.json",
    "global_experiment/SELECTION.json",
    "local_experiment/COMPLETE.json",
    "local_experiment/vocabulary.json",
)


class AutonomousRunError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path: Path, value: dict[str, object]) -> None:
    content = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def publish_status(
    status_directory: Path,
    stage: str,
    *,
    detail: str,
    terminal: bool = False,
    artifacts: list[dict[str, object]] | None = None,
) -> None:
    atomic_json(
        status_directory / "status.json",
        {
            "schemaVersion": 1,
            "architectureId": ARCHITECTURE_ID,
            "stage": stage,
            "detail": detail,
            "terminal": terminal,
            "updatedAt": utc_now(),
            "artifacts": artifacts or [],
        },
    )


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def start_status_server(status_directory: Path, port: int) -> http.server.ThreadingHTTPServer:
    def handler(*args: object, **kwargs: object) -> QuietHandler:
        return QuietHandler(
            *args,
            directory=str(status_directory),
            **kwargs,
        )

    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def validate_relative_member(name: str) -> None:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts:
        raise AutonomousRunError(f"unsafe archive member: {name}")


def extract_archive(archive: Path, output: Path) -> None:
    if output.exists():
        raise AutonomousRunError(f"extraction output already exists: {output}")
    output.mkdir(parents=True)
    try:
        import zstandard
    except ImportError as error:
        raise AutonomousRunError(
            "autonomous extraction requires the pinned zstandard package"
        ) from error
    member_count = 0
    with archive.open("rb") as source:
        decompressor = zstandard.ZstdDecompressor()
        with decompressor.stream_reader(source) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for member in tar:
                    member_count += 1
                    validate_relative_member(member.name)
                    if not member.isfile():
                        raise AutonomousRunError(
                            "GPU input archive contains a non-file member: "
                            f"{member.name}"
                        )
                    tar.extract(member, output, filter="data")
    if member_count == 0:
        raise AutonomousRunError("GPU input archive is empty")


def validate_extracted_input(root: Path) -> dict[str, object]:
    freeze_path = root / "INPUT_FREEZE.json"
    if not freeze_path.is_file():
        raise AutonomousRunError("GPU input archive is missing INPUT_FREEZE.json")
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("schemaVersion") != 1:
        raise AutonomousRunError("GPU input freeze has wrong schema")
    if freeze.get("architectureId") != ARCHITECTURE_ID:
        raise AutonomousRunError("GPU input freeze has wrong architecture")
    if freeze.get("containsHoldoutAudio") is not False:
        raise AutonomousRunError("GPU input freeze claims to contain holdout audio")
    if freeze.get("containsHoldoutReference") is not False:
        raise AutonomousRunError("GPU input freeze claims to contain holdout reference")
    rows = freeze.get("files")
    if not isinstance(rows, list) or not rows:
        raise AutonomousRunError("GPU input freeze has no file inventory")
    expected = {"INPUT_FREEZE.json"}
    for row in rows:
        if not isinstance(row, dict):
            raise AutonomousRunError("GPU input inventory row is invalid")
        relative = str(row.get("path", ""))
        validate_relative_member(relative)
        if relative in expected:
            raise AutonomousRunError(f"duplicate GPU input inventory path: {relative}")
        expected.add(relative)
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise AutonomousRunError(f"GPU input member is not a regular file: {relative}")
        if path.stat().st_size != int(row.get("bytes", -1)):
            raise AutonomousRunError(f"GPU input member size mismatch: {relative}")
        if sha256(path) != row.get("sha256"):
            raise AutonomousRunError(f"GPU input member hash mismatch: {relative}")
    observed = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise AutonomousRunError(
            f"GPU input tree differs from freeze; missing={missing}, extra={extra}"
        )
    return freeze


def run_logged(command: list[str], log_path: Path, cwd: Path) -> None:
    with log_path.open("a") as log:
        log.write(
            json.dumps(
                {"startedAt": utc_now(), "command": command},
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        )
        log.flush()
        os.fsync(log.fileno())
        process = subprocess.Popen(
            command,
            cwd=cwd,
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
        log.write(
            json.dumps(
                {"endedAt": utc_now(), "returnCode": return_code},
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        )
        log.flush()
        os.fsync(log.fileno())
    if return_code != 0:
        raise AutonomousRunError(
            f"command failed with exit code {return_code}: {' '.join(command)}"
        )


def normalized_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o644
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def build_evidence_archive(run_directory: Path, log_path: Path, output: Path) -> None:
    candidates: list[tuple[str, Path]] = [("autonomous-run.log", log_path)]
    for relative in PUBLIC_EVIDENCE_PATHS:
        path = run_directory / relative
        if path.is_file():
            candidates.append((relative, path))
    logs = run_directory / "logs"
    if logs.is_dir():
        candidates.extend(
            (f"logs/{path.name}", path)
            for path in sorted(logs.iterdir())
            if path.is_file()
        )
    scores = run_directory / "candidate_scores"
    if scores.is_dir():
        candidates.extend(
            (f"candidate_scores/{path.name}", path)
            for path in sorted(scores.iterdir())
            if path.is_file()
        )
    candidates.sort(key=lambda item: item[0])
    inventory = [
        {"path": name, "bytes": path.stat().st_size, "sha256": sha256(path)}
        for name, path in candidates
    ]
    freeze_bytes = (
        json.dumps(
            {
                "schemaVersion": 1,
                "architectureId": ARCHITECTURE_ID,
                "files": inventory,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()
    with tarfile.open(output, mode="w", format=tarfile.PAX_FORMAT) as tar:
        tar.addfile(
            normalized_info("EVIDENCE_FREEZE.json", len(freeze_bytes)),
            io.BytesIO(freeze_bytes),
        )
        for name, path in candidates:
            with path.open("rb") as source:
                tar.addfile(normalized_info(name, path.stat().st_size), source)


def artifact_row(path: Path, public_name: str) -> dict[str, object]:
    return {
        "path": public_name,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def execute(arguments: argparse.Namespace) -> list[dict[str, object]]:
    archive = arguments.archive.resolve()
    if not archive.is_file():
        raise AutonomousRunError(f"GPU input archive does not exist: {archive}")
    if sha256(archive) != arguments.expected_archive_sha256:
        raise AutonomousRunError("GPU input archive SHA-256 mismatch")
    extracted = arguments.workspace / "input"
    publish_status(
        arguments.status_directory,
        "extracting",
        detail="verified compressed archive; extracting frozen input",
    )
    extract_archive(archive, extracted)
    freeze = validate_extracted_input(extracted)
    if freeze.get("recordingCount") != 213:
        raise AutonomousRunError("GPU input archive must contain exactly 213 recordings")

    experiment = extracted / "experiment"
    corpus = extracted / "corpus_bundle"
    run_directory = arguments.workspace / "development_run"
    log_path = arguments.status_directory / "run.log"
    publish_status(
        arguments.status_directory,
        "bootstrap",
        detail="installing and validating frozen GPU runtime",
    )
    run_logged(
        ["bash", str(experiment / "scripts/gpu_bootstrap.sh")],
        log_path,
        extracted,
    )
    publish_status(
        arguments.status_directory,
        "training",
        detail="running local EEND and global speaker-memory development pipeline",
    )
    run_logged(
        [
            "python",
            str(experiment / "scripts/run_gpu_development.py"),
            "--experiment-root",
            str(experiment),
            "--corpus-bundle",
            str(corpus),
            "--output",
            str(run_directory),
            "--wavlm-model-id",
            "microsoft/wavlm-base-plus",
            "--wavlm-revision",
            WAVLM_REVISION,
            "--workers",
            "4",
        ],
        log_path,
        extracted,
    )
    model = run_directory / "mask_global_memory_eend_vc_v1.tar"
    model_evidence = model.with_suffix(model.suffix + ".json")
    completion = run_directory / "DEVELOPMENT_COMPLETE.json"
    for path in (model, model_evidence, completion):
        if not path.is_file():
            raise AutonomousRunError(f"development run is missing output: {path}")
    completion_data = json.loads(completion.read_text())
    if completion_data.get("modelBundleSHA256") != sha256(model):
        raise AutonomousRunError("development completion model hash mismatch")

    public_model = arguments.status_directory / model.name
    public_model_evidence = arguments.status_directory / model_evidence.name
    public_completion = arguments.status_directory / completion.name
    shutil.copyfile(model, public_model)
    shutil.copyfile(model_evidence, public_model_evidence)
    shutil.copyfile(completion, public_completion)
    evidence_archive = arguments.status_directory / "development_evidence.tar"
    build_evidence_archive(run_directory, log_path, evidence_archive)
    return [
        artifact_row(public_model, public_model.name),
        artifact_row(public_model_evidence, public_model_evidence.name),
        artifact_row(public_completion, public_completion.name),
        artifact_row(evidence_archive, evidence_archive.name),
        artifact_row(log_path, log_path.name),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expected-archive-sha256", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--status-directory", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19123)
    arguments = parser.parse_args()
    if len(arguments.expected_archive_sha256) != 64:
        parser.error("expected archive SHA-256 must contain 64 hexadecimal characters")
    if arguments.workspace.exists():
        parser.error(f"workspace already exists: {arguments.workspace}")
    if arguments.status_directory.exists():
        parser.error(
            f"status directory already exists: {arguments.status_directory}"
        )
    arguments.workspace.mkdir(parents=True)
    arguments.status_directory.mkdir(parents=True)
    server = start_status_server(arguments.status_directory, arguments.port)
    publish_status(
        arguments.status_directory,
        "starting",
        detail="autonomous GPU runner is online",
    )
    try:
        artifacts = execute(arguments)
    except Exception as error:
        publish_status(
            arguments.status_directory,
            "failed",
            detail=f"{type(error).__name__}: {error}",
            terminal=True,
        )
    else:
        publish_status(
            arguments.status_directory,
            "complete",
            detail="development model and evidence are ready",
            terminal=True,
            artifacts=artifacts,
        )
    threading.Event().wait()
    server.shutdown()


if __name__ == "__main__":
    main()
