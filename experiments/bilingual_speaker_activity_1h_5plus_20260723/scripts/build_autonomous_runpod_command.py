#!/usr/bin/env python3
"""Build the frozen, secretless RunPod autonomous startup command."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from pathlib import Path


RUNPODCTL_VERSION = "1.14.4"
RUNPODCTL_URL = (
    "https://github.com/runpod/runpodctl/releases/download/v1.14.4/"
    "runpodctl_1.14.4_linux_amd64.tar.gz"
)
RUNPODCTL_ARCHIVE_SHA256 = (
    "12f0f44dd4d7bd82afeb29cd498b5748d842cad61074e898974a8992dec1572c"
)
ZSTANDARD_VERSION = "0.23.0"
AUTONOMOUS_RUNNER_FILENAME = "run_autonomous_gpu_development.py"


class CommandBuildError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_relay_code(value: str) -> str:
    parts = value.split("-")
    if (
        len(parts) != 5
        or any(not part for part in parts)
        or not parts[-1].isdigit()
    ):
        raise CommandBuildError(
            "relay code must contain exactly five non-empty dash-separated "
            "parts and end in the runpodctl numeric checksum"
        )
    return value


def validate_inputs(
    archive: Path,
    manifest_path: Path,
    runner: Path,
) -> dict[str, object]:
    for path, label in (
        (archive, "GPU archive"),
        (manifest_path, "GPU archive manifest"),
        (runner, "autonomous runner"),
    ):
        if not path.is_file() or path.is_symlink():
            raise CommandBuildError(f"{label} is not a regular file: {path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("architectureId") != "mask_global_memory_eend_vc_v1":
        raise CommandBuildError("GPU archive manifest has wrong architecture")
    if manifest.get("archiveFilename") != archive.name:
        raise CommandBuildError("GPU archive manifest filename mismatch")
    if manifest.get("archiveSHA256") != sha256(archive):
        raise CommandBuildError("GPU archive hash differs from manifest")
    if manifest.get("archiveByteCount") != archive.stat().st_size:
        raise CommandBuildError("GPU archive byte count differs from manifest")
    if manifest.get("archiveFileCount") != 451:
        raise CommandBuildError("autonomous GPU archive must contain 451 files")
    if manifest.get("recordingCount") != 213:
        raise CommandBuildError("autonomous GPU archive must contain 213 recordings")
    if manifest.get("containsHoldoutAudio") is not False:
        raise CommandBuildError("GPU archive manifest claims to contain holdout audio")
    if manifest.get("containsHoldoutReference") is not False:
        raise CommandBuildError(
            "GPU archive manifest claims to contain holdout reference"
        )
    return manifest


def download_bootstrap_python() -> str:
    return ";".join(
        (
            "import hashlib,os,tarfile,urllib.request",
            "from pathlib import Path",
            "p=Path('/tmp/runpodctl-linux-amd64.tar.gz')",
            f"urllib.request.urlretrieve({RUNPODCTL_URL!r},p)",
            "observed=hashlib.sha256(p.read_bytes()).hexdigest()",
            (
                f"assert observed=={RUNPODCTL_ARCHIVE_SHA256!r},"
                "(observed,'runpodctl archive hash mismatch')"
            ),
            "d=Path('/tmp/runpodctl-1.14.4')",
            "d.mkdir()",
            "tarfile.open(p,'r:gz').extractall(d,filter='data')",
            "os.chmod(d/'runpodctl',0o755)",
        )
    )


def file_hash_check_python(path: str, expected: str) -> str:
    return ";".join(
        (
            "import hashlib",
            "from pathlib import Path",
            f"p=Path({path!r})",
            "observed=hashlib.sha256(p.read_bytes()).hexdigest()",
            f"assert observed=={expected!r},(p,observed,'hash mismatch')",
        )
    )


def build_docker_arguments(
    relay_code: str,
    archive: Path,
    manifest: dict[str, object],
    runner: Path,
) -> str:
    relay_code = validate_relay_code(relay_code)
    runner_hash = sha256(runner)
    transport = "/workspace/transport"
    remote_archive = f"{transport}/{archive.name}"
    remote_runner = f"{transport}/{AUTONOMOUS_RUNNER_FILENAME}"
    shell_lines = (
        "set -euo pipefail",
        f"test ! -e {shlex.quote(transport)}",
        f"mkdir {shlex.quote(transport)}",
        f"cd {shlex.quote(transport)}",
        f"python -c {shlex.quote(download_bootstrap_python())}",
        (
            "/tmp/runpodctl-1.14.4/runpodctl receive "
            f"{shlex.quote(relay_code)}"
        ),
        (
            "python -c "
            f"{shlex.quote(file_hash_check_python(remote_runner, runner_hash))}"
        ),
        (
            "python -c "
            f"{shlex.quote(file_hash_check_python(remote_archive, str(manifest['archiveSHA256'])))}"
        ),
        (
            "python -m pip install --no-cache-dir --only-binary=:all: "
            f"zstandard=={ZSTANDARD_VERSION}"
        ),
        (
            "exec python "
            f"{shlex.quote(remote_runner)} "
            f"--archive {shlex.quote(remote_archive)} "
            f"--expected-archive-sha256 {shlex.quote(str(manifest['archiveSHA256']))} "
            "--workspace /workspace/mask-autonomous-development "
            "--status-directory /workspace/mask-autonomous-status "
            "--port 19123"
        ),
    )
    return shlex.join(["bash", "-lc", "\n".join(shell_lines)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relay-code", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        archive = arguments.archive.resolve()
        runner = arguments.runner.resolve()
        manifest = validate_inputs(
            archive,
            arguments.manifest.resolve(),
            runner,
        )
        docker_arguments = build_docker_arguments(
            arguments.relay_code,
            archive,
            manifest,
            runner,
        )
    except (CommandBuildError, OSError, KeyError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "schemaVersion": 1,
                "archive": str(archive),
                "archiveSHA256": manifest["archiveSHA256"],
                "runner": str(runner),
                "runnerSHA256": sha256(runner),
                "relayCode": arguments.relay_code,
                "senderCommand": [
                    "runpodctl",
                    "send",
                    str(archive),
                    str(runner),
                ],
                "dockerArguments": docker_arguments,
                "proxyStatusURLTemplate": (
                    "https://{pod_id}-19123.proxy.runpod.net/status.json"
                ),
                "runpodctlVersion": RUNPODCTL_VERSION,
                "runpodctlArchiveSHA256": RUNPODCTL_ARCHIVE_SHA256,
                "zstandardVersion": ZSTANDARD_VERSION,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
