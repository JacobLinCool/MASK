#!/usr/bin/env python3
"""Download and hash-freeze the official AMI scenario train/development partition."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.request
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath


FROZEN_SELECTION_SHA256 = (
    "ee0ee03ba6ebc7297b428d8aa9a875d138d96c1234c493981598239c3ef2b201"
)
DOWNLOAD_WORKERS = 4


class DownloadError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def meeting_splits(selection: dict[str, object]) -> dict[str, str]:
    training_groups = selection.get("trainingSessionGroups")
    development_groups = selection.get("developmentSessionGroups")
    exclusions = selection.get("excludedMeetings")
    if (
        not isinstance(training_groups, list)
        or not isinstance(development_groups, list)
        or not isinstance(exclusions, list)
    ):
        raise DownloadError("AMI selection has invalid group lists")
    excluded = {str(value) for value in exclusions}
    training = tuple(
        f"{group}{suffix}"
        for group in (str(value) for value in training_groups)
        for suffix in "abcd"
        if f"{group}{suffix}" not in excluded
    )
    development = tuple(
        f"{group}{suffix}"
        for group in (str(value) for value in development_groups)
        for suffix in "abcd"
    )
    if len(training) != int(selection["expectedTrainingMeetingCount"]):
        raise DownloadError("AMI training selection has the wrong meeting count")
    if len(development) != int(selection["expectedDevelopmentMeetingCount"]):
        raise DownloadError("AMI development selection has the wrong meeting count")
    meetings = training + development
    if len(meetings) != int(selection["expectedMeetingCount"]):
        raise DownloadError("AMI selection does not match the frozen total")
    if len(meetings) != len(set(meetings)):
        raise DownloadError("AMI train/development selections overlap")
    return {
        **{meeting: "train" for meeting in training},
        **{meeting: "development" for meeting in development},
    }


def meeting_ids(selection: dict[str, object]) -> tuple[str, ...]:
    return tuple(meeting_splits(selection))


def download(url: str, destination: Path) -> dict[str, object]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size == 0:
            raise DownloadError(f"existing partial asset is invalid: {destination}")
        return {
            "path": str(destination),
            "url": url,
            "byteCount": destination.stat().st_size,
            "sha256": sha256(destination),
            "reused": True,
        }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "MILK Transcribe-research/1"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open(
            "wb"
        ) as output:
            status = response.getcode()
            if status != 200:
                raise DownloadError(f"unexpected HTTP status {status}: {url}")
            while block := response.read(1024 * 1024):
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size == 0:
            raise DownloadError(f"downloaded an empty file: {url}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": str(destination),
        "url": url,
        "byteCount": destination.stat().st_size,
        "sha256": sha256(destination),
        "reused": False,
    }


def validate_audio(path: Path) -> dict[str, object]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
    if channels not in {1, 2} or sample_width != 2 or sample_rate != 16000 or frame_count <= 0:
        raise DownloadError(
            f"AMI source audio violates 1--2 channel 16 kHz PCM16 contract: {path}"
        )
    return {
        "channels": channels,
        "sampleWidthBytes": sample_width,
        "sampleRateHz": sample_rate,
        "frameCount": frame_count,
        "durationSeconds": frame_count / sample_rate,
    }


def validate_reference_archive(
    path: Path,
    meetings: tuple[str, ...],
    revision: str,
    subtree: str,
) -> dict[str, object]:
    subtree_parts = PurePosixPath(subtree).parts
    if not subtree_parts or PurePosixPath(subtree).is_absolute():
        raise DownloadError("AMI reference subtree must be relative and non-empty")
    with zipfile.ZipFile(path) as archive:
        corrupt = archive.testzip()
        names = tuple(
            sorted(name for name in archive.namelist() if not name.endswith("/"))
        )
        selected: dict[str, str] = {}
        roots: set[str] = set()
        for name in names:
            member = PurePosixPath(name)
            parts = member.parts
            if not parts:
                continue
            roots.add(parts[0])
            if (
                len(parts) != len(subtree_parts) + 3
                or tuple(parts[1 : 1 + len(subtree_parts)]) != subtree_parts
                or parts[-2] not in {"train", "dev", "test"}
                or member.suffix != ".rttm"
            ):
                continue
            meeting = member.stem
            if meeting not in meetings:
                continue
            if meeting in selected:
                raise DownloadError(
                    f"AMI reference contains duplicate RTTM for {meeting}"
                )
            if not archive.read(name).strip():
                raise DownloadError(f"AMI reference RTTM is empty: {name}")
            selected[meeting] = name
    if corrupt is not None:
        raise DownloadError(f"AMI reference ZIP contains a corrupt member: {corrupt}")
    if not names:
        raise DownloadError("AMI reference ZIP contains no files")
    if len(roots) != 1 or not next(iter(roots)).endswith(revision):
        raise DownloadError("AMI reference ZIP root does not match frozen revision")
    missing = sorted(set(meetings) - selected.keys())
    if missing:
        raise DownloadError(f"AMI reference is missing selected RTTMs: {missing}")
    return {
        "memberCount": len(names),
        "selectedRTTMCount": len(selected),
        "selectedRTTMMembers": dict(sorted(selected.items())),
        "firstMember": names[0],
        "lastMember": names[-1],
    }


def write_freeze(path: Path, payload: dict[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    freeze_path = output / "DOWNLOAD_FREEZE.json"
    if freeze_path.exists():
        raise DownloadError(f"snapshot is already frozen: {freeze_path}")
    selection_path = arguments.selection.resolve()
    if sha256(selection_path) != FROZEN_SELECTION_SHA256:
        raise DownloadError("AMI selection does not match the frozen SHA-256")
    selection = json.loads(selection_path.read_text())
    if selection.get("schemaVersion") != 1:
        raise DownloadError("unsupported AMI selection schema")
    splits = meeting_splits(selection)
    meetings = tuple(splits)

    reference_url = str(selection["referenceArchiveURL"])
    reference_revision = str(selection["referenceRevision"])
    reference_path = output / "references" / Path(reference_url).name
    reference = download(reference_url, reference_path)
    reference["archive"] = validate_reference_archive(
        reference_path,
        meetings,
        reference_revision,
        str(selection["referenceSubtree"]),
    )
    mirror = str(selection["audioMirrorRoot"]).rstrip("/")
    channel = str(selection["audioChannel"])
    expected_paths = {reference_path.relative_to(output)}

    def download_meeting(meeting: str) -> dict[str, object]:
        filename = f"{meeting}.{channel}.wav"
        url = f"{mirror}/{meeting}/audio/{filename}"
        destination = output / "audio" / filename
        row = download(url, destination)
        row.update(
            {
                "meetingId": meeting,
                "split": splits[meeting],
                "audio": validate_audio(destination),
            }
        )
        return row

    for meeting in meetings:
        expected_paths.add(
            Path("audio") / f"{meeting}.{channel}.wav"
        )
    audio_rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(
        max_workers=DOWNLOAD_WORKERS, thread_name_prefix="ami-download"
    ) as executor:
        for index, row in enumerate(
            executor.map(download_meeting, meetings), start=1
        ):
            audio_rows.append(row)
            print(
                json.dumps(
                    {
                        "downloaded": index,
                        "total": len(meetings),
                        "meetingId": row["meetingId"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    actual_paths = {
        path.relative_to(output)
        for path in output.rglob("*")
        if path.is_file() and path != freeze_path
    }
    if actual_paths != expected_paths:
        missing = sorted(str(path) for path in expected_paths - actual_paths)
        unexpected = sorted(str(path) for path in actual_paths - expected_paths)
        raise DownloadError(
            f"AMI snapshot inventory mismatch; missing={missing}, unexpected={unexpected}"
        )
    reference["path"] = str(reference_path.relative_to(output))
    for row in audio_rows:
        row["path"] = str(Path(str(row["path"])).relative_to(output))
    freeze = {
        "schemaVersion": 1,
        "sourceCorpus": selection["sourceCorpus"],
        "partition": selection["partition"],
        "license": selection["license"],
        "selectionSHA256": sha256(selection_path),
        "annotationSource": selection["annotationSource"],
        "annotationVersion": selection["annotationVersion"],
        "downloadWorkers": DOWNLOAD_WORKERS,
        "meetingCount": len(meetings),
        "trainingMeetingCount": sum(
            split == "train" for split in splits.values()
        ),
        "developmentMeetingCount": sum(
            split == "development" for split in splits.values()
        ),
        "reference": {
            **reference,
            "repository": selection["referenceRepository"],
            "revision": reference_revision,
            "subtree": selection["referenceSubtree"],
            "derivation": selection["referenceDerivation"],
            "repositoryLicense": selection["referenceRepositoryLicense"],
        },
        "audio": audio_rows,
    }
    write_freeze(freeze_path, freeze)


if __name__ == "__main__":
    try:
        main()
    except (
        DownloadError,
        OSError,
        ValueError,
        urllib.error.URLError,
        wave.Error,
        zipfile.BadZipFile,
    ) as error:
        raise SystemExit(str(error)) from error
