#!/usr/bin/env python3
"""Build ERes2NetV2 profiles from an explicitly labelled enrollment recording."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch

from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2
from speakerlab.models.campplus.DTDNN import CAMPPlus
from speakerlab.process.processor import FBank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--rttm", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--backbone", choices=("eres2netv2", "campplus"), required=True
    )
    parser.add_argument("--max-windows-per-speaker", type=int)
    return parser.parse_args()


def unit_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True), np.finfo(np.float32).eps
    )


def labelled_solo_windows(rttm: Path, duration: float) -> list[tuple[str, float, float]]:
    segments = []
    for line in rttm.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start = float(fields[3])
            segments.append((fields[7], start, start + float(fields[4])))
    labels = sorted({label for label, _, _ in segments})
    label_index = {label: index for index, label in enumerate(labels)}
    step = 0.01
    frame_count = int(np.ceil(duration / step))
    masks = np.zeros(frame_count, dtype=np.uint16)
    for label, start, end in segments:
        first = max(0, int(np.floor(start / step)))
        stop = min(frame_count, int(np.ceil(end / step)))
        masks[first:stop] |= np.uint16(1 << label_index[label])

    result = []
    for label in labels:
        target = np.uint16(1 << label_index[label])
        active = masks == target
        boundaries = np.flatnonzero(np.diff(np.pad(active.astype(np.int8), (1, 1))))
        for first, stop in boundaries.reshape(-1, 2):
            # The same 250 ms total collar as evaluation protects enrollment boundaries.
            start = first * step + 0.125
            end = stop * step - 0.125
            while start + 1.5 <= end:
                result.append((label, start, start + 1.5))
                start += 1.5
    if set(label for label, _, _ in result) != set(labels):
        raise ValueError("at least one enrolled speaker has no clean 1.5 second window")
    return result


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with wave.open(str(args.audio), "rb") as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (
            16_000,
            1,
            2,
        ):
            raise ValueError("expected mono 16 kHz signed-16-bit PCM")
        duration = reader.getnframes() / reader.getframerate()
        audio = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(
            np.float32
        ) / 32768
    windows = labelled_solo_windows(args.rttm, duration)
    if args.max_windows_per_speaker is not None:
        if args.max_windows_per_speaker <= 0:
            raise ValueError("max windows per speaker must be positive")
        retained = []
        counts: dict[str, int] = {}
        for item in sorted(windows, key=lambda value: (value[1], value[0])):
            label = item[0]
            if counts.get(label, 0) < args.max_windows_per_speaker:
                retained.append(item)
                counts[label] = counts.get(label, 0) + 1
        windows = retained

    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    if args.backbone == "eres2netv2":
        model = ERes2NetV2(
            feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2
        )
        model_id = "iic/speech_eres2netv2_sv_zh-cn_16k-common@v1.0.1"
    else:
        model = CAMPPlus(feat_dim=80, embedding_size=192)
        model_id = "iic/speech_campplus_sv_zh_en_16k-common_advanced@v1.0.0"
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()
    feature_extractor = FBank(80, sample_rate=16_000, mean_nor=True)
    waveforms = np.stack(
        [
            audio[int(round(start * 16_000)) : int(round(end * 16_000))]
            for _, start, end in windows
        ]
    )
    batches = []
    for batch_start in range(0, len(waveforms), args.batch_size):
        values = torch.from_numpy(
            waveforms[batch_start : batch_start + args.batch_size]
        ).unsqueeze(1)
        features = torch.vmap(feature_extractor)(values)
        batches.append(unit_rows(model(features).cpu().numpy().astype(np.float32)))
        completed = min(batch_start + args.batch_size, len(waveforms))
        print(f"enrollment {completed}/{len(waveforms)}", flush=True)
    embeddings = np.concatenate(batches)
    labels = np.asarray([label for label, _, _ in windows])
    profile_labels = sorted(set(labels.tolist()))
    profiles = np.stack(
        [
            unit_rows(embeddings[labels == label].mean(axis=0, keepdims=True))[0]
            for label in profile_labels
        ]
    )
    counts = np.asarray([int(np.sum(labels == label)) for label in profile_labels])
    if not np.isfinite(profiles).all():
        raise ValueError("enrollment profile contains a non-finite value")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        profiles=profiles,
        profile_labels=np.asarray(profile_labels),
        profile_window_counts=counts,
        window_embeddings=embeddings,
        window_labels=labels,
        window_starts=np.asarray([start for _, start, _ in windows]),
        window_ends=np.asarray([end for _, _, end in windows]),
        model_id=np.asarray([model_id]),
        enrollment_policy=np.asarray(
            [
                json.dumps(
                    {
                        "speech": "reference-labelled single-speaker enrollment only",
                        "windowSeconds": 1.5,
                        "stepSeconds": 1.5,
                        "boundaryCollarSecondsTotal": 0.25,
                        "profile": "unit mean of every clean enrollment window",
                        "maximumWindowsPerSpeaker": args.max_windows_per_speaker,
                    },
                    sort_keys=True,
                )
            ]
        ),
    )


if __name__ == "__main__":
    main()
