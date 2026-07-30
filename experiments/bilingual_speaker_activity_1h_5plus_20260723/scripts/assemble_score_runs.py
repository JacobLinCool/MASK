#!/usr/bin/env python3
"""Assemble append-only Swift score records into the bilingual gate JSONL table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


class AssemblyError(ValueError):
    pass


def assemble(inputs: list[Path], output: Path) -> None:
    if output.exists():
        raise AssemblyError(f"output already exists: {output}")
    if not inputs:
        raise AssemblyError("at least one score input is required")
    rows: list[dict[str, object]] = []
    ids: set[str] = set()
    for path in inputs:
        row = json.loads(path.read_text())
        if row.get("schemaVersion") != 1:
            raise AssemblyError(f"{path}: unsupported score schema")
        recording_id = row.get("recordingId")
        if not isinstance(recording_id, str) or not recording_id:
            raise AssemblyError(f"{path}: missing recordingId")
        if recording_id in ids:
            raise AssemblyError(f"duplicate recordingId: {recording_id}")
        ids.add(recording_id)
        rows.append(row)
    rows.sort(key=lambda row: (str(row["language"]), str(row["recordingId"])))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        assemble(arguments.input, arguments.output)
    except (AssemblyError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
