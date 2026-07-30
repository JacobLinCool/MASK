#!/usr/bin/env python3
"""Extract CAM++ embeddings on an already frozen window layout."""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
import torch

from speakerlab.models.campplus.DTDNN import CAMPPlus
from speakerlab.process.processor import FBank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--layout-npz", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def circle_pad(values: np.ndarray, length: int) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(length, dtype=np.float32)
    return np.tile(values, (length + len(values) - 1) // len(values))[:length]


def unit_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True), np.finfo(np.float32).eps
    )


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    layout = np.load(args.layout_npz, allow_pickle=False)
    starts = layout["window_starts"].astype(np.float64)
    ends = layout["window_ends"].astype(np.float64)
    owners = layout["window_owner_indices"].astype(np.int64)
    with wave.open(str(args.audio), "rb") as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (
            16_000,
            1,
            2,
        ):
            raise ValueError("expected mono 16 kHz signed-16-bit PCM")
        audio = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(
            np.float32
        ) / 32768
    waveforms = np.stack(
        [
            circle_pad(
                audio[
                    int(round(start * 16_000)) : int(round(end * 16_000))
                ],
                24_000,
            )
            for start, end in zip(starts, ends, strict=True)
        ]
    )

    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    model = CAMPPlus(feat_dim=80, embedding_size=192)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()
    feature_extractor = FBank(80, sample_rate=16_000, mean_nor=True)
    batches = []
    for batch_start in range(0, len(waveforms), args.batch_size):
        values = torch.from_numpy(
            waveforms[batch_start : batch_start + args.batch_size]
        ).unsqueeze(1)
        features = torch.vmap(feature_extractor)(values)
        batches.append(unit_rows(model(features).cpu().numpy().astype(np.float32)))
        completed = min(batch_start + args.batch_size, len(waveforms))
        print(f"campplus {completed}/{len(waveforms)}", flush=True)
    window_embeddings = np.concatenate(batches)
    segment_count = int(owners.max()) + 1
    segment_embeddings = np.stack(
        [
            unit_rows(
                window_embeddings[owners == index].mean(axis=0, keepdims=True)
            )[0]
            for index in range(segment_count)
        ]
    )
    if not np.isfinite(window_embeddings).all() or not np.isfinite(segment_embeddings).all():
        raise ValueError("CAM++ emitted a non-finite embedding")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        embeddings=segment_embeddings,
        window_embeddings=window_embeddings,
        window_owner_indices=owners,
        window_starts=starts,
        window_ends=ends,
        chunk_counts=layout["chunk_counts"],
        segment_ids=layout["segment_ids"],
        model_id=np.asarray(
            ["iic/speech_campplus_sv_zh_en_16k-common_advanced@v1.0.0"]
        ),
    )


if __name__ == "__main__":
    main()
