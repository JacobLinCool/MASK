from __future__ import annotations

import importlib.util
import json
import hashlib
import io
import sys
import tarfile
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prepare_corpus = load("prepare_corpus")
evaluate_gate = load("evaluate_bilingual_gate")
prepare_icsi = load("prepare_icsi_sdm")
prepare_aishell = load("prepare_aishell4_holdouts")
prepare_libricss = load("prepare_libricss_training")
assemble_corpus = load("assemble_bilingual_corpus")
assemble_scores = load("assemble_score_runs")
package_gpu = load("package_gpu_corpus")
prepare_global_memory = load("prepare_global_memory_eend_vc")
run_gpu_development = load("run_gpu_development")
autonomous_gpu = load("run_autonomous_gpu_development")
autonomous_command = load("build_autonomous_runpod_command")
download_ami = load("download_ami_snapshot")
prepare_ami_corpus = load("prepare_ami_corpus")
prepare_aishell_corpus = load("prepare_aishell4_corpus")
holdout_contract = load("holdout_inference_contract")
package_holdout = load("package_holdout_inference_corpus")
run_frozen_holdout = load("run_frozen_holdout_inference")
score_frozen_holdouts = load("score_frozen_holdouts")
package_frozen_gpu = load("package_frozen_holdout_gpu_input")


class PipelineTests(unittest.TestCase):
    def make_audio(self, root: Path, name: str) -> Path:
        path = root / f"{name}.wav"
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(b"\0\0" * 160)
        return path

    def make_rttm(self, root: Path, name: str, speakers: int = 5) -> Path:
        path = root / f"{name}.rttm"
        path.write_text(
            "\n".join(
                f"SPEAKER {name} 1 {(occurrence * speakers + index) * 2.5} 2.0 <NA> <NA> S{index} <NA> <NA>"
                for occurrence in range(2)
                for index in range(speakers)
            )
            + "\n"
        )
        return path

    def holdout_rows(self, root: Path) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for language in ("en", "zh"):
            for index in range(3):
                recording_id = f"{language}-holdout-{index + 1}"
                rows.append(
                    {
                        "recording_id": recording_id,
                        "language": language,
                        "audio_filepath": str(
                            self.make_audio(root, recording_id)
                        ),
                        "offset": 0,
                        "duration": 3600.0,
                        "label": "infer",
                        "text": "-",
                    }
                )
        return rows

    def make_model_bundle(
        self,
        path: Path,
        *,
        extra_member: bool = False,
    ) -> None:
        recipe = ROOT / "configs/global_memory_eend_vc_recipe.json"
        local = b"local-checkpoint"
        global_checkpoint = b"global-checkpoint"
        recipe_bytes = recipe.read_bytes()
        recipe_data = json.loads(recipe_bytes)
        wavlm = recipe_data["dependencies"]["wavlm"]
        freeze = {
            "schemaVersion": 1,
            "architectureId": "mask_global_memory_eend_vc_v1",
            "recipeSHA256": hashlib.sha256(recipe_bytes).hexdigest(),
            "localCheckpointSHA256": hashlib.sha256(local).hexdigest(),
            "globalCheckpointSHA256": hashlib.sha256(global_checkpoint).hexdigest(),
            "wavlmModelId": wavlm["modelId"],
            "wavlmRevision": wavlm["revision"],
            "decode": "categorical-argmax",
            "fixedPassCount": 2,
        }
        members = {
            "MODEL_FREEZE.json": (
                json.dumps(freeze, indent=2, sort_keys=True) + "\n"
            ).encode(),
            "global.pt": global_checkpoint,
            "local.pt": local,
            "recipe.json": recipe_bytes,
        }
        if extra_member:
            members["reference.rttm"] = b"forbidden"
        with tarfile.open(path, mode="w") as archive:
            for name, content in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))

    def test_preparation_separates_holdout_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            cases = [
                ("zh-train", "zh", "train"),
                ("en-train", "en", "train"),
                ("zh-development", "zh", "development"),
                ("en-development", "en", "development"),
            ]
            cases += [(f"zh-holdout-{index}", "zh", "holdout") for index in range(3)]
            cases += [(f"en-holdout-{index}", "en", "holdout") for index in range(3)]
            for recording_id, language, split in cases:
                rows.append(
                    {
                        "recording_id": recording_id,
                        "language": language,
                        "split": split,
                        "group_id": f"group-{recording_id}",
                        "speaker_namespace": f"people-{recording_id}",
                        "audio_path": str(self.make_audio(root, recording_id)),
                        "rttm_path": str(self.make_rttm(root, recording_id)),
                    }
                )
            corpus = root / "corpus.jsonl"
            corpus.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = root / "prepared"
            with mock.patch.object(prepare_corpus, "read_wav", return_value=3600.0):
                prepare_corpus.prepare(corpus, output, "full")

            inference = [
                json.loads(line)
                for line in (output / "holdout_inference_manifest.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(inference), 6)
            self.assertTrue(all("rttm_filepath" not in row for row in inference))
            self.assertTrue(all("num_speakers" not in row for row in inference))
            development_inference = [
                json.loads(line)
                for line in (output / "development_inference_manifest.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(len(development_inference), 2)
            self.assertTrue(
                all("rttm_filepath" not in row for row in development_inference)
            )
            self.assertTrue(
                all("num_speakers" not in row for row in development_inference)
            )
            freeze = json.loads((output / "freeze.json").read_text())
            self.assertFalse(freeze["inferenceManifestContainsReference"])

    def test_partition_rejects_a_speaker_crossing_splits(self) -> None:
        record = prepare_corpus.Recording
        common = {
            "language": "zh",
            "group_id": "group",
            "speaker_namespace": "people",
            "audio_path": Path("audio.wav"),
            "rttm_path": Path("audio.rttm"),
            "duration_seconds": 3600.0,
            "speaker_ids": ("S1", "S2", "S3", "S4", "S5"),
            "rttm_segments": tuple(
                prepare_corpus.RTTMSegment(f"S{index}", float(index), float(index) + 0.5)
                for index in range(5)
            ),
            "audio_sha256": "a" * 64,
            "rttm_sha256": "b" * 64,
        }
        records = [
            record(recording_id="train", split="train", **common),
            record(
                recording_id="holdout",
                split="holdout",
                group_id="other-group",
                **{key: value for key, value in common.items() if key != "group_id"},
            ),
        ]
        with self.assertRaisesRegex(prepare_corpus.CorpusError, "crosses data splits"):
            prepare_corpus.validate_partitions(
                records, frozenset({"train", "holdout"})
            )

    def test_icsi_turns_preserve_overlap_and_merge_only_same_speaker(self) -> None:
        turns = prepare_icsi.merge_same_speaker_overlaps(
            [
                prepare_icsi.Turn("A", 0.0, 2.0),
                prepare_icsi.Turn("B", 1.0, 3.0),
                prepare_icsi.Turn("A", 1.5, 2.5),
                prepare_icsi.Turn("A", 3.0, 4.0),
            ]
        )
        self.assertEqual(
            turns,
            [
                prepare_icsi.Turn("A", 0.0, 2.5),
                prepare_icsi.Turn("B", 1.0, 3.0),
                prepare_icsi.Turn("A", 3.0, 4.0),
            ],
        )

    def test_icsi_partition_rejects_development_speaker_leak(self) -> None:
        records = [
            prepare_icsi.SelectionRecord("dev", "development", Path("dev.sph")),
            prepare_icsi.SelectionRecord("test", "holdout", Path("test.sph")),
        ]
        turns = {
            "dev": [prepare_icsi.Turn(f"S{i}", float(i), float(i + 1)) for i in range(5)],
            "test": [
                prepare_icsi.Turn("S0" if i == 0 else f"T{i}", float(i), float(i + 1))
                for i in range(5)
            ],
        }
        with self.assertRaisesRegex(prepare_icsi.PreparationError, "share global ICSI"):
            prepare_icsi.validate_partitions(records, turns)

    def test_aishell_composition_offsets_sources_and_truncates_at_one_hour(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.rttm"
            second = root / "second.rttm"
            first.write_text("SPEAKER first 1 10.0 5.0 <NA> <NA> A <NA> <NA>\n")
            second.write_text("SPEAKER second 1 1600.0 200.0 <NA> <NA> B <NA> <NA>\n")
            holdout = prepare_aishell.Holdout(
                "test",
                ("A", "B", "C", "D", "E"),
                (
                    prepare_aishell.Source(
                        "first", 1900.0, "a" * 64, "b" * 64, root / "first.flac", first
                    ),
                    prepare_aishell.Source(
                        "second", 1900.0, "c" * 64, "d" * 64, root / "second.flac", second
                    ),
                ),
            )
            self.assertEqual(
                prepare_aishell.composite_turns(holdout),
                [
                    prepare_aishell.Turn("A", 10.0, 15.0),
                    prepare_aishell.Turn("B", 3500.0, 3600.0),
                ],
            )

    def test_aishell_room_mapping_excludes_r002_holdout_by_structure(self) -> None:
        development = prepare_aishell_corpus.ELIGIBLE_ROOM.fullmatch(
            "20200707_R001S01C01"
        )
        training = prepare_aishell_corpus.ELIGIBLE_ROOM.fullmatch(
            "20200707_R003S01C01"
        )
        holdout = prepare_aishell_corpus.ELIGIBLE_ROOM.fullmatch(
            "20200707_R002S01C01"
        )
        self.assertIsNotNone(development)
        self.assertIsNotNone(training)
        self.assertIsNone(holdout)
        assert development is not None and training is not None
        self.assertEqual(
            prepare_aishell_corpus.ROOM_SPLITS[development.group("room")],
            "development",
        )
        self.assertEqual(
            prepare_aishell_corpus.ROOM_SPLITS[training.group("room")],
            "train",
        )
        self.assertEqual(
            prepare_aishell_corpus.SOURCE_PARTITIONS,
            {
                "train_L": frozenset({"1"}),
                "test": frozenset({"3", "4"}),
            },
        )

    def test_libricss_parser_preserves_overlap_and_all_speakers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            meeting_info = Path(directory) / "meeting_info.txt"
            meeting_info.write_text(
                "start_time\tend_time\tspeaker\tutterance_id\ttranscription\n"
                "0.0\t2.0\tA\ta-1\tONE\n"
                "1.0\t3.0\tB\tb-1\tTWO\n"
            )
            self.assertEqual(
                prepare_libricss.read_meeting_info(meeting_info),
                [
                    prepare_libricss.Turn("A", 0.0, 2.0),
                    prepare_libricss.Turn("B", 1.0, 3.0),
                ],
            )

    def test_global_memory_local_labels_use_frozen_ten_slot_powerset(self) -> None:
        record = prepare_corpus.Recording(
            recording_id="meeting",
            language="en",
            split="train",
            group_id="group",
            speaker_namespace="people",
            audio_path=Path("meeting.wav"),
            rttm_path=Path("meeting.rttm"),
            duration_seconds=16.0,
            speaker_ids=("A", "B", "C", "D", "E"),
            rttm_segments=(
                prepare_corpus.RTTMSegment("A", 0.0, 2.0),
                prepare_corpus.RTTMSegment("B", 1.0, 3.0),
                prepare_corpus.RTTMSegment("C", 4.0, 6.0),
                prepare_corpus.RTTMSegment("D", 7.0, 9.0),
                prepare_corpus.RTTMSegment("E", 10.0, 12.0),
            ),
            audio_sha256="a" * 64,
            rttm_sha256="b" * 64,
        )
        row, histogram = prepare_global_memory.local_window_row(record, 0.0)
        self.assertEqual(row["localSpeakerCount"], 5)
        self.assertEqual(row["powersetClassIndices"][0], 1)
        self.assertEqual(row["powersetClassIndices"][50], 11)
        self.assertEqual(histogram["2"], 50)
        self.assertEqual(row["ignoredFrameIndices"], [])

    def test_global_memory_preparation_never_emits_holdout_in_development_scope(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split in ("train", "development", "holdout"):
                for language in ("zh", "en"):
                    count = 3 if split == "holdout" else 1
                    for index in range(count):
                        recording_id = f"{language}-{split}-{index}"
                        rows.append(
                            {
                                "recording_id": recording_id,
                                "language": language,
                                "split": split,
                                "group_id": f"group-{recording_id}",
                                "speaker_namespace": f"people-{recording_id}",
                                "audio_path": str(self.make_audio(root, recording_id)),
                                "rttm_path": str(self.make_rttm(root, recording_id)),
                            }
                        )
            manifest = root / "corpus.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            development_manifest = root / "development.jsonl"
            development_manifest.write_text(
                "".join(
                    json.dumps(row) + "\n"
                    for row in rows
                    if row["split"] in {"train", "development"}
                )
            )
            output = root / "prepared"
            with mock.patch.object(prepare_corpus, "read_wav", return_value=64.0):
                audit = prepare_global_memory.prepare(
                    development_manifest, output, "development-only"
                )
            freeze = json.loads((output / "FREEZE.json").read_text())
            self.assertFalse(freeze["containsHoldout"])
            self.assertEqual(freeze["includedSplits"], ["development", "train"])
            self.assertFalse(any("holdout" in name for name in freeze["files"]))
            self.assertEqual(set(audit["localWindowCountBySplit"]), {"train", "development"})

    def test_corpus_assembler_rejects_a_non_training_libricss_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            libricss = root / "libricss.jsonl"
            ami = root / "ami.jsonl"
            aishell_corpus = root / "aishell-corpus.jsonl"
            icsi = root / "icsi.jsonl"
            aishell = root / "aishell.jsonl"
            libricss.write_text(json.dumps({"language": "en", "split": "holdout"}) + "\n")
            ami.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "recording_id": f"ami-{meeting}-array1-01",
                            "group_id": f"ami-{meeting[:-1]}",
                            "speaker_namespace": "ami-global",
                            "language": "en",
                            "split": split,
                        }
                    )
                    for meeting, split in (
                        ("ES2002a", "train"),
                        ("ES2003a", "development"),
                    )
                )
                + "\n"
            )
            aishell_corpus.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in (
                        {
                            "recording_id": "aishell4-r003-train",
                            "group_id": "aishell4-r003",
                            "language": "zh",
                            "split": "train",
                        },
                        {
                            "recording_id": "aishell4-r001-development",
                            "group_id": "aishell4-r001",
                            "language": "zh",
                            "split": "development",
                        },
                    )
                )
                + "\n"
            )
            icsi.write_text(json.dumps({"language": "en", "split": "development"}) + "\n")
            aishell.write_text(json.dumps({"language": "zh", "split": "holdout"}) + "\n")
            with self.assertRaisesRegex(assemble_corpus.AssemblyError, "training records"):
                assemble_corpus.assemble(
                    libricss,
                    ami,
                    aishell_corpus,
                    icsi,
                    aishell,
                )

    def test_corpus_assembler_consumes_one_frozen_aishell_row_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def write(name: str, rows: list[dict[str, object]]) -> Path:
                path = root / name
                path.write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
                return path

            rows = assemble_corpus.assemble(
                write(
                    "libricss.jsonl",
                    [
                        {
                            "recording_id": "libricss-train",
                            "language": "en",
                            "split": "train",
                        }
                    ],
                ),
                write(
                    "ami.jsonl",
                    [
                        {
                            "recording_id": "ami-es2002a-array1-01",
                            "group_id": "ami-es2002",
                            "speaker_namespace": "ami-global",
                            "language": "en",
                            "split": "train",
                        },
                        {
                            "recording_id": "ami-es2003a-array1-01",
                            "group_id": "ami-es2003",
                            "speaker_namespace": "ami-global",
                            "language": "en",
                            "split": "development",
                        },
                    ],
                ),
                write(
                    "aishell-corpus.jsonl",
                    [
                        {
                            "recording_id": "aishell4-r003-train",
                            "group_id": "aishell4-r003",
                            "language": "zh",
                            "split": "train",
                        },
                        {
                            "recording_id": "aishell4-r001-development",
                            "group_id": "aishell4-r001",
                            "language": "zh",
                            "split": "development",
                        },
                    ],
                ),
                write(
                    "icsi.jsonl",
                    [
                        {
                            "recording_id": "icsi-development",
                            "language": "en",
                            "split": "development",
                        }
                    ],
                ),
                write(
                    "aishell-holdout.jsonl",
                    [
                        {
                            "recording_id": "aishell4-r002-holdout",
                            "language": "zh",
                            "split": "holdout",
                        }
                    ],
                ),
            )
            self.assertEqual(len(rows), 7)
            self.assertEqual(
                {
                    row["split"]
                    for row in rows
                    if str(row["recording_id"]).startswith("aishell4-r00")
                },
                {"train", "development", "holdout"},
            )

    def test_ami_selection_expands_to_116_usable_sdm_meetings(self) -> None:
        selection_path = ROOT / "configs" / "ami_selection.json"
        selection = json.loads(selection_path.read_text())
        self.assertEqual(
            download_ami.sha256(selection_path),
            download_ami.FROZEN_SELECTION_SHA256,
        )
        meetings = download_ami.meeting_ids(selection)
        splits = download_ami.meeting_splits(selection)
        self.assertEqual(len(meetings), 116)
        self.assertEqual(sum(value == "train" for value in splits.values()), 96)
        self.assertEqual(
            sum(value == "development" for value in splits.values()), 20
        )
        self.assertNotIn("IS1002a", meetings)
        self.assertNotIn("IS1003b", meetings)
        self.assertNotIn("IS1005d", meetings)
        self.assertNotIn("IS1007d", meetings)
        self.assertIn("ES2002a", meetings)
        self.assertIn("TS3012d", meetings)
        self.assertEqual(splits["ES2003a"], "development")

    def test_ami_downloader_reuses_only_valid_frozen_assets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "asset.bin"
            existing.write_bytes(b"frozen")
            row = download_ami.download("https://invalid.example/asset", existing)
            self.assertTrue(row["reused"])
            self.assertEqual(row["sha256"], download_ami.sha256(existing))

            selection = json.loads((ROOT / "configs" / "ami_selection.json").read_text())
            reference = root / "reference.zip"
            revision = selection["referenceRevision"]
            member = (
                f"AMI-diarization-setup-{revision}/only_words/rttms/train/"
                "ES2002a.rttm"
            )
            with zipfile.ZipFile(reference, "w") as archive:
                archive.writestr(
                    member,
                    "SPEAKER ES2002a 1 0.5 1.0 <NA> <NA> FEE005 <NA> <NA>\n",
                )
            inventory = download_ami.validate_reference_archive(
                reference,
                ("ES2002a",),
                revision,
                selection["referenceSubtree"],
            )
            self.assertEqual(inventory["selectedRTTMCount"], 1)
            self.assertEqual(
                inventory["selectedRTTMMembers"]["ES2002a"], member
            )

            audio = self.make_audio(root, "ami")
            metadata = download_ami.validate_audio(audio)
            self.assertEqual(metadata["sampleRateHz"], 16000)

    def test_ami_rttm_parser_preserves_global_participant_identity(self) -> None:
        content = (
            "SPEAKER ES2002a 1 0.5 1.0 <NA> <NA> FEE005 <NA> <NA>\n"
            "SPEAKER ES2002a 1 1.0 0.5 <NA> <NA> MEE008 <NA> <NA>\n"
        ).encode()
        turns = prepare_ami_corpus.parse_rttm(content, "ES2002a", 2.0)
        self.assertEqual(
            [turn.speaker for turn in turns],
            ["FEE005", "MEE008"],
        )
        normalized = prepare_ami_corpus.encode_rttm(
            "ami-es2002a-array1-01", turns
        ).decode()
        self.assertIn("FEE005", normalized)
        self.assertIn("MEE008", normalized)
        self.assertNotIn("SPEAKER_A", normalized)

    def test_ami_preparer_normalizes_stereo_source_by_frozen_channel_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            destination = root / "destination.wav"
            with wave.open(str(source), "wb") as audio:
                audio.setnchannels(2)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\x01\x00\x02\x00\x03\x00\x04\x00")
            metadata = prepare_ami_corpus.normalize_audio(source, destination)
            self.assertEqual(metadata["sourceChannelCount"], 2)
            self.assertEqual(metadata["preparedChannelCount"], 1)
            with wave.open(str(destination), "rb") as audio:
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.readframes(2), b"\x01\x00\x03\x00")

    def test_ami_preparer_materializes_exact_frozen_partition(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot"
            (snapshot / "audio").mkdir(parents=True)
            (snapshot / "references").mkdir()
            selection_path = ROOT / "configs" / "ami_selection.json"
            selection = json.loads(selection_path.read_text())
            splits = download_ami.meeting_splits(selection)
            revision = selection["referenceRevision"]
            reference_path = snapshot / "references" / "reference.zip"
            audio_rows = []
            with zipfile.ZipFile(reference_path, "w") as archive:
                for meeting, split in splits.items():
                    audio = self.make_audio(snapshot / "audio", meeting)
                    audio_rows.append(
                        {
                            "meetingId": meeting,
                            "split": split,
                            "path": str(audio.relative_to(snapshot)),
                            "sha256": prepare_ami_corpus.sha256(audio),
                        }
                    )
                    archive.writestr(
                        f"AMI-diarization-setup-{revision}/only_words/rttms/"
                        f"train/{meeting}.rttm",
                        f"SPEAKER {meeting} 1 0.0000 0.0050 <NA> <NA> "
                        "FEE001 <NA> <NA>\n"
                        f"SPEAKER {meeting} 1 0.0050 0.0050 <NA> <NA> "
                        "MEE001 <NA> <NA>\n",
                    )
            freeze = {
                "schemaVersion": 1,
                "selectionSHA256": download_ami.FROZEN_SELECTION_SHA256,
                "meetingCount": 116,
                "trainingMeetingCount": 96,
                "developmentMeetingCount": 20,
                "reference": {
                    "path": str(reference_path.relative_to(snapshot)),
                    "sha256": prepare_ami_corpus.sha256(reference_path),
                    "repository": selection["referenceRepository"],
                    "revision": revision,
                    "subtree": selection["referenceSubtree"],
                    "derivation": selection["referenceDerivation"],
                },
                "audio": audio_rows,
            }
            (snapshot / "DOWNLOAD_FREEZE.json").write_text(
                json.dumps(freeze, sort_keys=True)
            )
            output = root / "prepared"
            result = prepare_ami_corpus.prepare(
                snapshot,
                selection_path,
                output,
            )
            self.assertEqual(result["meetingCount"], 116)
            self.assertEqual(result["trainingMeetingCount"], 96)
            self.assertEqual(result["developmentMeetingCount"], 20)
            rows = [
                json.loads(line)
                for line in (output / "corpus_rows.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 116)
            self.assertEqual({row["speaker_namespace"] for row in rows}, {"ami-global"})
            self.assertEqual(
                {row["split"] for row in rows},
                {"train", "development"},
            )

    def test_development_checkpoint_selection_uses_minimum_attribution_then_loss(self) -> None:
        rows = [
            {
                "globalEpoch": 1,
                "minimumDevelopmentAttributionAccuracy": 0.981,
                "developmentLoss": 2.0,
            },
            {
                "globalEpoch": 2,
                "minimumDevelopmentAttributionAccuracy": 0.980,
                "developmentLoss": 0.2,
            },
            {
                "globalEpoch": 3,
                "minimumDevelopmentAttributionAccuracy": 0.981,
                "developmentLoss": 1.0,
            },
        ]
        selected = run_gpu_development.select_development_candidate(rows)
        self.assertEqual(selected["globalEpoch"], 3)

    def test_expanded_gpu_corpus_contract_requires_real_bilingual_coverage(self) -> None:
        rows = [
            {
                "recording_id": f"ami-train-{index:03d}",
                "split": "train",
                "language": "en",
            }
            for index in range(96)
        ]
        rows += [
            {
                "recording_id": f"ami-development-{index:03d}",
                "split": "development",
                "language": "en",
            }
            for index in range(20)
        ]
        rows += [
            {
                "recording_id": f"libricss-{index:03d}",
                "split": "train",
                "language": "en",
            }
            for index in range(60)
        ]
        rows += [
            {
                "recording_id": f"aishell4-r003-{index:03d}",
                "split": "train",
                "language": "zh",
            }
            for index in range(2)
        ]
        rows += [
            {
                "recording_id": f"aishell4-r004-{index:03d}",
                "split": "train",
                "language": "zh",
            }
            for index in range(2)
        ]
        rows += [
            {
                "recording_id": f"aishell4-r001-development-{index:03d}",
                "split": "development",
                "language": "zh",
            }
            for index in range(2)
        ]
        summary = run_gpu_development.validate_corpus_rows(rows)
        self.assertEqual(summary["amiTrainingMeetingCount"], 96)
        self.assertEqual(summary["amiDevelopmentMeetingCount"], 20)
        self.assertEqual(summary["developmentByLanguage"], {"en": 20, "zh": 2})
        with self.assertRaisesRegex(
            run_gpu_development.PipelineError, "96 usable AMI SDM train"
        ):
            run_gpu_development.validate_corpus_rows(rows[1:])

    def test_autonomous_gpu_runner_rejects_an_unfrozen_input_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            member = root / "experiment" / "code.py"
            member.parent.mkdir()
            member.write_text("frozen")
            freeze = {
                "schemaVersion": 1,
                "architectureId": autonomous_gpu.ARCHITECTURE_ID,
                "containsHoldoutAudio": False,
                "containsHoldoutReference": False,
                "files": [
                    {
                        "path": "experiment/code.py",
                        "bytes": member.stat().st_size,
                        "sha256": autonomous_gpu.sha256(member),
                    }
                ],
            }
            (root / "INPUT_FREEZE.json").write_text(json.dumps(freeze))
            observed = autonomous_gpu.validate_extracted_input(root)
            self.assertEqual(observed["architectureId"], autonomous_gpu.ARCHITECTURE_ID)
            (root / "experiment" / "unfrozen.py").write_text("forbidden")
            with self.assertRaisesRegex(
                autonomous_gpu.AutonomousRunError, "differs from freeze"
            ):
                autonomous_gpu.validate_extracted_input(root)

    def test_autonomous_gpu_evidence_archive_is_hash_frozen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            run.mkdir()
            log = root / "run.log"
            log.write_text("evidence\n")
            (run / "DEVELOPMENT_COMPLETE.json").write_text("{}\n")
            (run / "logs").mkdir()
            (run / "logs" / "training.log").write_text("complete\n")
            output = root / "evidence.tar"
            autonomous_gpu.build_evidence_archive(run, log, output)
            with tarfile.open(output) as archive:
                names = archive.getnames()
                self.assertEqual(
                    names,
                    [
                        "EVIDENCE_FREEZE.json",
                        "DEVELOPMENT_COMPLETE.json",
                        "autonomous-run.log",
                        "logs/training.log",
                    ],
                )
                freeze = json.loads(
                    archive.extractfile("EVIDENCE_FREEZE.json").read()
                )
                self.assertEqual(
                    [row["path"] for row in freeze["files"]],
                    [
                        "DEVELOPMENT_COMPLETE.json",
                        "autonomous-run.log",
                        "logs/training.log",
                    ],
                )

    def test_autonomous_runpod_command_is_secretless_and_hash_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "input.tar.zst"
            archive.write_bytes(b"frozen archive")
            runner = root / autonomous_command.AUTONOMOUS_RUNNER_FILENAME
            runner.write_text("print('runner')\n")
            manifest = {
                "architectureId": "mask_global_memory_eend_vc_v1",
                "archiveFilename": archive.name,
                "archiveSHA256": autonomous_command.sha256(archive),
                "archiveByteCount": archive.stat().st_size,
                "archiveFileCount": 451,
                "recordingCount": 213,
                "containsHoldoutAudio": False,
                "containsHoldoutReference": False,
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            validated = autonomous_command.validate_inputs(
                archive, manifest_path, runner
            )
            docker_arguments = autonomous_command.build_docker_arguments(
                "7241-output-probe-mask-4",
                archive,
                validated,
                runner,
            )
            self.assertIn(manifest["archiveSHA256"], docker_arguments)
            self.assertIn(autonomous_command.sha256(runner), docker_arguments)
            self.assertIn("zstandard==0.23.0", docker_arguments)
            self.assertIn("runpodctl receive", docker_arguments)
            self.assertNotIn("api_key", docker_arguments.lower())
            self.assertNotIn("token", docker_arguments.lower())
            with self.assertRaisesRegex(
                autonomous_command.CommandBuildError, "exactly five"
            ):
                autonomous_command.validate_relay_code(
                    "malformed-relay-code"
                )

    def run_rows(self, minimum: float) -> list[dict[str, object]]:
        return [
            {
                "recordingId": f"{language}-{index}",
                "language": language,
                "metric": "mask_speaker_attribution_accuracy_v1",
                "value": minimum if index == 0 and language == "zh" else 0.99,
                "attemptId": "1",
                "referenceAvailableAtInference": False,
                "audioDurationSeconds": 3600.0,
                "referenceSpeakerCount": 7,
                "architectureId": "activity-model",
                "modelSHA256": "c" * 64,
            }
            for language in ("zh", "en")
            for index in range(3)
        ]

    def test_gate_uses_exclusive_minimum_not_average(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            acceptance = ROOT / "configs" / "acceptance.json"
            runs = root / "runs.jsonl"
            runs.write_text("".join(json.dumps(row) + "\n" for row in self.run_rows(0.976)))
            result = evaluate_gate.evaluate(acceptance, runs)
            self.assertTrue(result["passed"])
            self.assertEqual(result["minimumAcrossAllRecordings"], 0.976)

            runs.write_text("".join(json.dumps(row) + "\n" for row in self.run_rows(0.975)))
            result = evaluate_gate.evaluate(acceptance, runs)
            self.assertFalse(result["passed"])

    def test_score_assembly_is_deterministic_and_rejects_duplicate_recordings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            second = root / "second.json"
            first = root / "first.json"
            second.write_text(
                json.dumps(
                    {"schemaVersion": 1, "recordingId": "zh-2", "language": "zh"}
                )
            )
            first.write_text(
                json.dumps(
                    {"schemaVersion": 1, "recordingId": "en-1", "language": "en"}
                )
            )
            output = root / "runs.jsonl"
            assemble_scores.assemble([second, first], output)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([row["recordingId"] for row in rows], ["en-1", "zh-2"])

            duplicate = root / "duplicate.json"
            duplicate.write_text(first.read_text())
            with self.assertRaisesRegex(assemble_scores.AssemblyError, "duplicate"):
                assemble_scores.assemble([first, duplicate], root / "duplicate.jsonl")

    def test_gpu_bundle_is_portable_and_hash_frozen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = self.make_audio(root, "meeting")
            rttm = self.make_rttm(root, "meeting")
            manifest = root / "corpus.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "recording_id": "meeting",
                        "language": "en",
                        "split": "train",
                        "group_id": "group",
                        "speaker_namespace": "people",
                        "audio_path": str(audio),
                        "rttm_path": str(rttm),
                    }
                )
                + "\n"
            )
            output = root / "bundle"
            package_gpu.package(manifest, output, frozenset({"train"}))
            row = json.loads((output / "corpus.jsonl").read_text())
            self.assertEqual(row["audio_path"], "audio/meeting.wav")
            self.assertEqual(row["rttm_path"], "rttm/meeting.rttm")
            freeze = json.loads((output / "BUNDLE_FREEZE.json").read_text())
            self.assertEqual(freeze["schemaVersion"], 2)
            self.assertEqual(freeze["recordingCount"], 1)
            self.assertEqual(freeze["includedSplits"], ["train"])
            self.assertFalse(freeze["containsHoldout"])
            self.assertNotIn("sourceManifestPath", freeze)
            self.assertNotIn("sourceAudioPath", freeze["records"][0])
            self.assertEqual(
                freeze["records"][0]["audioSHA256"], package_gpu.sha256(audio)
            )

    def test_gpu_development_bundle_excludes_holdout_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split in ("train", "development", "holdout"):
                recording_id = f"meeting-{split}"
                rows.append(
                    {
                        "recording_id": recording_id,
                        "language": "en",
                        "split": split,
                        "group_id": f"group-{split}",
                        "speaker_namespace": f"people-{split}",
                        "audio_path": str(self.make_audio(root, recording_id)),
                        "rttm_path": str(self.make_rttm(root, recording_id)),
                    }
                )
            manifest = root / "corpus.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = root / "bundle"
            package_gpu.package(
                manifest, output, frozenset({"train", "development"})
            )
            packaged = [
                json.loads(line)
                for line in (output / "corpus.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                {row["split"] for row in packaged}, {"train", "development"}
            )
            self.assertFalse((output / "audio" / "meeting-holdout.wav").exists())
            self.assertFalse((output / "rttm" / "meeting-holdout.rttm").exists())
            freeze = json.loads((output / "BUNDLE_FREEZE.json").read_text())
            self.assertEqual(freeze["excludedRecordingCount"], 1)
            self.assertFalse(freeze["containsHoldout"])

    def test_holdout_inference_package_contains_only_reference_free_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "source_inference.jsonl"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in self.holdout_rows(root))
            )
            output = root / "inference_corpus"
            with mock.patch.object(
                holdout_contract, "validate_wav", return_value=3600.0
            ):
                package_holdout.package(manifest, output)
                rows, freeze = holdout_contract.validate_inference_corpus(output)
            self.assertEqual(len(rows), 6)
            self.assertFalse(freeze["containsReferenceRTTM"])
            self.assertFalse(freeze["containsReferenceMetadata"])
            self.assertTrue(all(set(row) == holdout_contract.MANIFEST_FIELDS for row in rows))
            self.assertTrue(all("speaker" not in key for row in rows for key in row))
            self.assertEqual(
                {
                    path.relative_to(output).parts[0]
                    for path in output.rglob("*")
                    if path.is_file()
                },
                {"audio", "INFERENCE_FREEZE.json", "inference_manifest.jsonl"},
            )

    def test_holdout_inference_contract_rejects_even_null_speaker_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = self.holdout_rows(root)
            rows[0]["num_speakers"] = None
            manifest = root / "leaky.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with mock.patch.object(
                holdout_contract, "validate_wav", return_value=3600.0
            ), self.assertRaisesRegex(
                holdout_contract.HoldoutContractError, "non-contract fields"
            ):
                holdout_contract.validate_manifest(
                    manifest, require_relative_audio=False
                )

    def test_holdout_inference_contract_rejects_untracked_corpus_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "source_inference.jsonl"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in self.holdout_rows(root))
            )
            output = root / "inference_corpus"
            with mock.patch.object(
                holdout_contract, "validate_wav", return_value=3600.0
            ):
                package_holdout.package(manifest, output)
                (output / "audio" / "reference.rttm").write_text("forbidden")
                with self.assertRaisesRegex(
                    holdout_contract.HoldoutContractError, "untracked files"
                ):
                    holdout_contract.validate_inference_corpus(output)

    def test_model_bundle_contract_rejects_extra_tar_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "valid.tar"
            self.make_model_bundle(valid)
            evidence = holdout_contract.validate_model_bundle(
                valid, ROOT / "configs/global_memory_eend_vc_recipe.json"
            )
            self.assertEqual(
                evidence["modelBundleSHA256"], holdout_contract.sha256(valid)
            )

            invalid = root / "invalid.tar"
            self.make_model_bundle(invalid, extra_member=True)
            with self.assertRaisesRegex(
                holdout_contract.HoldoutContractError, "exactly the four"
            ):
                holdout_contract.validate_model_bundle(
                    invalid, ROOT / "configs/global_memory_eend_vc_recipe.json"
                )

    def test_frozen_gpu_archive_inventory_has_only_model_code_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            model = temporary / "model.tar"
            model.write_bytes(b"frozen-model")
            inference_corpus = temporary / "inference"
            (inference_corpus / "audio").mkdir(parents=True)
            (inference_corpus / "inference_manifest.jsonl").write_text("{}\n")
            (inference_corpus / "INFERENCE_FREEZE.json").write_text("{}\n")
            for index in range(6):
                (inference_corpus / "audio" / f"meeting-{index}.wav").write_bytes(
                    b"audio"
                )
            files = package_frozen_gpu.build_file_inventory(
                ROOT, model, inference_corpus
            )
            names = {name for name, _, _ in files}
            expected_experiment = {
                f"experiment/{relative}"
                for relative in package_frozen_gpu.EXPERIMENT_FILES
            }
            expected_corpus = {
                "inference_corpus/" + path.relative_to(inference_corpus).as_posix()
                for path in inference_corpus.rglob("*")
                if path.is_file()
            }
            self.assertEqual(
                names,
                expected_experiment | {"model/model.tar"} | expected_corpus,
            )
            self.assertFalse(any(name.endswith(".rttm") for name in names))
            self.assertFalse(
                any("/reference" in name.lower() for name in names)
            )

    def test_frozen_prediction_completion_requires_exact_six_recordings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction = root / "predictions"
            prediction.mkdir()
            global_checkpoint = root / "global.pt"
            global_checkpoint.write_bytes(b"global")
            rows = self.holdout_rows(root)
            records = []
            for row in rows[:-1]:
                path = prediction / f"{row['recording_id']}.rttm"
                path.write_text("")
                records.append(
                    {
                        "recordingId": row["recording_id"],
                        "predictedSpeakerCount": 5,
                        "rttmPath": path.name,
                        "rttmSHA256": holdout_contract.sha256(path),
                        "referenceAvailableAtInference": False,
                    }
                )
            completion = {
                "schemaVersion": 1,
                "architectureId": "mask_global_memory_eend_vc_v1",
                "decode": "categorical-argmax",
                "fixedPassCount": 2,
                "globalCheckpointSHA256": holdout_contract.sha256(
                    global_checkpoint
                ),
                "recordings": records,
            }
            (prediction / "INFERENCE_COMPLETE.json").write_text(
                json.dumps(completion)
            )
            with self.assertRaisesRegex(
                run_frozen_holdout.FrozenInferenceError, "incomplete"
            ):
                run_frozen_holdout.validate_prediction_completion(
                    prediction, rows, global_checkpoint
                )

    def test_final_reference_scoring_is_bound_to_preparation_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inference_corpus = root / "inference"
            (inference_corpus / "audio").mkdir(parents=True)
            inference_rows: list[dict[str, object]] = []
            reference_rows: list[dict[str, object]] = []
            inventory: list[dict[str, object]] = []
            for language in ("en", "zh"):
                for index in range(3):
                    recording_id = f"{language}-{index}"
                    source_audio = self.make_audio(root, f"source-{recording_id}")
                    packaged_audio = inference_corpus / "audio" / f"{recording_id}.wav"
                    packaged_audio.write_bytes(source_audio.read_bytes())
                    rttm = self.make_rttm(root, recording_id)
                    base = {
                        "recording_id": recording_id,
                        "language": language,
                        "offset": 0,
                        "duration": 3600.0,
                        "label": "infer",
                        "text": "-",
                    }
                    inference_rows.append(
                        {
                            **base,
                            "audio_filepath": f"audio/{recording_id}.wav",
                        }
                    )
                    reference_rows.append(
                        {
                            **base,
                            "audio_filepath": str(source_audio),
                            "num_speakers": 5,
                            "rttm_filepath": str(rttm),
                        }
                    )
                    inventory.append(
                        {
                            "recordingId": recording_id,
                            "language": language,
                            "split": "holdout",
                            "durationSeconds": 3600.0,
                            "referenceSpeakerCount": 5,
                            "audioSHA256": holdout_contract.sha256(source_audio),
                            "rttmSHA256": holdout_contract.sha256(rttm),
                        }
                    )
            reference_manifest = root / "reference.jsonl"
            reference_manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in reference_rows)
            )
            preparation_freeze = root / "freeze.json"
            preparation_freeze.write_text(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "scope": "full",
                        "generatedFilesSHA256": {
                            "holdout_reference_manifest.jsonl": (
                                holdout_contract.sha256(reference_manifest)
                            )
                        },
                        "records": inventory,
                    }
                )
            )
            by_id = score_frozen_holdouts.validate_reference_manifest(
                reference_manifest,
                preparation_freeze,
                inference_rows,
                inference_corpus,
            )
            self.assertEqual(len(by_id), 6)

            Path(str(reference_rows[0]["rttm_filepath"])).write_text("changed")
            with self.assertRaisesRegex(
                score_frozen_holdouts.FinalScoringError,
                "differs from preparation freeze",
            ):
                score_frozen_holdouts.validate_reference_manifest(
                    reference_manifest,
                    preparation_freeze,
                    inference_rows,
                    inference_corpus,
                )

if __name__ == "__main__":
    unittest.main()
