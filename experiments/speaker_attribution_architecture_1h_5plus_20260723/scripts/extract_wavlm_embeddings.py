#!/usr/bin/env python3
"""Extract WavLM Base+ speaker-verification embeddings on a frozen layout."""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--layout-npz", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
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
                audio[int(round(start * 16_000)) : int(round(end * 16_000))],
                24_000,
            )
            for start, end in zip(starts, ends, strict=True)
        ]
    )

    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model)
    model = WavLMForXVector.from_pretrained(args.model).to(device).eval()
    batches = []
    with torch.inference_mode():
        for batch_start in range(0, len(waveforms), args.batch_size):
            values = feature_extractor(
                waveforms[batch_start : batch_start + args.batch_size].tolist(),
                sampling_rate=16_000,
                return_tensors="pt",
                padding=True,
            ).input_values.to(device)
            embeddings = model(values).embeddings.cpu().numpy().astype(np.float32)
            batches.append(unit_rows(embeddings))
            completed = min(batch_start + args.batch_size, len(waveforms))
            print(f"wavlm {completed}/{len(waveforms)} device={device}", flush=True)
    window_embeddings = np.concatenate(batches)
    payload: dict[str, np.ndarray] = {
        "window_embeddings": window_embeddings,
        "window_starts": starts,
        "window_ends": ends,
        "model_id": np.asarray(
            ["microsoft/wavlm-base-plus-sv@feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"]
        ),
    }
    if "window_owner_indices" in layout:
        owners = layout["window_owner_indices"].astype(np.int64)
        segment_count = int(owners.max()) + 1
        payload.update(
            {
                "embeddings": np.stack(
                    [
                        unit_rows(
                            window_embeddings[owners == index].mean(
                                axis=0, keepdims=True
                            )
                        )[0]
                        for index in range(segment_count)
                    ]
                ),
                "window_owner_indices": owners,
                "chunk_counts": layout["chunk_counts"],
                "segment_ids": layout["segment_ids"],
            }
        )
    if "window_labels" in layout:
        labels = layout["window_labels"]
        profile_labels = sorted(set(labels.tolist()))
        payload.update(
            {
                "window_labels": labels,
                "profile_labels": np.asarray(profile_labels),
                "profile_window_counts": np.asarray(
                    [int(np.sum(labels == label)) for label in profile_labels]
                ),
                "profiles": np.stack(
                    [
                        unit_rows(
                            window_embeddings[labels == label].mean(
                                axis=0, keepdims=True
                            )
                        )[0]
                        for label in profile_labels
                    ]
                ),
            }
        )
    if not all(np.isfinite(value).all() for value in payload.values() if value.dtype.kind in "fc"):
        raise ValueError("WavLM emitted a non-finite artifact")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)


if __name__ == "__main__":
    main()
