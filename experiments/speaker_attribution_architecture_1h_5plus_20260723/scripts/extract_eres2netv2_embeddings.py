#!/usr/bin/env python3
"""Extract official ERes2NetV2 segment embeddings for a frozen MOSS transcript."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch

from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2
from speakerlab.process.processor import FBank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def circle_pad(values: np.ndarray, length: int) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(length, dtype=np.float32)
    repetitions = (length + len(values) - 1) // len(values)
    return np.tile(values, repetitions)[:length]


def unit_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, np.finfo(np.float32).eps)


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    transcript = json.loads(args.transcript.read_text())
    segments = transcript["segments"]
    with wave.open(str(args.audio), "rb") as reader:
        if (
            reader.getframerate() != 16_000
            or reader.getnchannels() != 1
            or reader.getsampwidth() != 2
        ):
            raise ValueError("expected mono 16 kHz signed-16-bit PCM")
        audio = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(
            np.float32
        ) / 32768.0

    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    model = ERes2NetV2(
        feat_dim=80,
        embedding_size=192,
        baseWidth=26,
        scale=2,
        expansion=2,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    feature_extractor = FBank(80, sample_rate=16_000, mean_nor=True)

    chunk_samples = 24_000  # Official diarization recipe: 1.5 seconds.
    step_samples = 12_000  # Official diarization recipe: 0.75 seconds.
    waveforms: list[np.ndarray] = []
    owners: list[int] = []
    window_starts: list[float] = []
    window_ends: list[float] = []
    chunk_counts = np.zeros(len(segments), dtype=np.int64)
    for index, segment in enumerate(segments):
        first = max(0, int(round(float(segment["start"]) * 16_000)))
        stop = min(len(audio), int(round(float(segment["end"]) * 16_000)))
        if stop <= first:
            stop = min(len(audio), first + 1)
        start = first
        while start + chunk_samples < stop + step_samples:
            chunk = audio[start : min(start + chunk_samples, stop)]
            waveforms.append(circle_pad(chunk, chunk_samples))
            owners.append(index)
            window_starts.append(start / 16_000)
            window_ends.append(min(start + chunk_samples, stop) / 16_000)
            chunk_counts[index] += 1
            start += step_samples
        if chunk_counts[index] == 0:
            waveforms.append(circle_pad(audio[first:stop], chunk_samples))
            owners.append(index)
            window_starts.append(first / 16_000)
            window_ends.append(stop / 16_000)
            chunk_counts[index] = 1

    chunk_embeddings: list[np.ndarray] = []
    for batch_start in range(0, len(waveforms), args.batch_size):
        batch = torch.from_numpy(
            np.stack(waveforms[batch_start : batch_start + args.batch_size])
        ).unsqueeze(1)
        features = torch.vmap(feature_extractor)(batch)
        embeddings = model(features).cpu().numpy().astype(np.float32)
        chunk_embeddings.append(unit_rows(embeddings))
        completed = min(batch_start + args.batch_size, len(waveforms))
        print(f"eres2netv2 {completed}/{len(waveforms)}", flush=True)
    all_chunk_embeddings = np.concatenate(chunk_embeddings, axis=0)
    if not np.isfinite(all_chunk_embeddings).all():
        raise ValueError("ERes2NetV2 emitted a non-finite chunk embedding")
    segment_embeddings = np.zeros((len(segments), all_chunk_embeddings.shape[1]), dtype=np.float32)
    for index in range(len(segments)):
        members = np.flatnonzero(np.asarray(owners) == index)
        segment_embeddings[index] = unit_rows(
            all_chunk_embeddings[members].mean(axis=0, keepdims=True)
        )[0]
    if not np.isfinite(segment_embeddings).all() or np.any(chunk_counts == 0):
        raise ValueError("incomplete ERes2NetV2 segment embedding record")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        embeddings=segment_embeddings,
        window_embeddings=all_chunk_embeddings,
        window_owner_indices=np.asarray(owners, dtype=np.int64),
        window_starts=np.asarray(window_starts, dtype=np.float64),
        window_ends=np.asarray(window_ends, dtype=np.float64),
        chunk_counts=chunk_counts,
        segment_ids=np.asarray([f"moss-{index:06d}" for index in range(len(segments))]),
        model_id=np.asarray(["iic/speech_eres2netv2_sv_zh-cn_16k-common@v1.0.1"]),
    )


if __name__ == "__main__":
    main()
