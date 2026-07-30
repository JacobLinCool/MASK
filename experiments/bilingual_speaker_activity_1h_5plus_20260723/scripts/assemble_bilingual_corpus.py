#!/usr/bin/env python3
"""Assemble frozen source rows into one bilingual, split-disjoint corpus manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


class AssemblyError(ValueError):
    pass


def read_rows(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise AssemblyError(f"row source does not exist: {path}")
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise AssemblyError(f"{path}:{line_number}: row is not an object")
        rows.append(row)
    if not rows:
        raise AssemblyError(f"row source is empty: {path}")
    return rows


def assemble(
    libricss_rows: Path,
    ami_rows: Path,
    aishell_rows: Path,
    icsi_rows: Path,
    aishell_holdout_rows: Path,
) -> list[dict[str, object]]:
    libricss = read_rows(libricss_rows.resolve())
    ami = read_rows(ami_rows.resolve())
    aishell = read_rows(aishell_rows.resolve())
    aishell_training = [row for row in aishell if row.get("split") == "train"]
    aishell_development = [
        row for row in aishell if row.get("split") == "development"
    ]
    icsi = read_rows(icsi_rows.resolve())
    aishell_holdouts = read_rows(aishell_holdout_rows.resolve())
    if any(row.get("language") != "en" or row.get("split") != "train" for row in libricss):
        raise AssemblyError("LibriCSS rows must all be English training records")
    if any(
        row.get("language") != "en"
        or row.get("split") not in {"train", "development"}
        or not str(row.get("recording_id", "")).startswith("ami-")
        or not str(row.get("group_id", "")).startswith("ami-")
        or row.get("speaker_namespace") != "ami-global"
        for row in ami
    ):
        raise AssemblyError(
            "AMI rows must be canonical English train/development records in ami-global"
        )
    if {row["split"] for row in ami} != {"train", "development"}:
        raise AssemblyError("AMI rows must contain both official train and development")
    if any(row.get("language") != "en" for row in icsi):
        raise AssemblyError("ICSI rows must all be English")
    if any(
        row.get("language") != "zh" or row.get("split") != "train"
        for row in aishell_training
    ):
        raise AssemblyError("AISHELL-4 training rows must all be Mandarin training records")
    if any(
        "r001" in str(row.get("recording_id", "")).lower()
        or "r002" in str(row.get("recording_id", "")).lower()
        or "r001" in str(row.get("group_id", "")).lower()
        or "r002" in str(row.get("group_id", "")).lower()
        for row in aishell_training
    ):
        raise AssemblyError("AISHELL-4 R001/R002 cannot enter training")
    if any(
        row.get("language") != "zh" or row.get("split") != "development"
        for row in aishell_development
    ):
        raise AssemblyError(
            "AISHELL-4 development rows must all be Mandarin development records"
        )
    if any(
        "r001" not in str(row.get("recording_id", "")).lower()
        and "r001" not in str(row.get("group_id", "")).lower()
        for row in aishell_development
    ):
        raise AssemblyError("AISHELL-4 Mandarin development must use R001")
    if len(aishell) != len(aishell_training) + len(aishell_development):
        raise AssemblyError(
            "AISHELL-4 corpus rows may contain only train and development"
        )
    if not aishell_training or not aishell_development:
        raise AssemblyError(
            "AISHELL-4 corpus rows must contain both train and development"
        )
    if any(row.get("language") != "zh" or row.get("split") != "holdout" for row in aishell_holdouts):
        raise AssemblyError("AISHELL-4 holdout rows must all be Mandarin holdouts")
    rows = (
        libricss
        + ami
        + aishell_training
        + aishell_development
        + icsi
        + aishell_holdouts
    )
    ids = [row.get("recording_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise AssemblyError("assembled recording IDs are not unique")
    return sorted(
        rows,
        key=lambda row: (str(row["split"]), str(row["language"]), str(row["recording_id"])),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--libricss-rows", type=Path, required=True)
    parser.add_argument("--ami-rows", type=Path, required=True)
    parser.add_argument("--aishell-rows", type=Path, required=True)
    parser.add_argument("--icsi-rows", type=Path, required=True)
    parser.add_argument("--aishell-holdout-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error(f"output already exists: {arguments.output}")
    try:
        rows = assemble(
            arguments.libricss_rows,
            arguments.ami_rows,
            arguments.aishell_rows,
            arguments.icsi_rows,
            arguments.aishell_holdout_rows,
        )
    except (AssemblyError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    )


if __name__ == "__main__":
    main()
