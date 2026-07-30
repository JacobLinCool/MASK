#!/usr/bin/env python3
"""Evaluate a complete FSMN-VAD → ERes2NetV2 → global graph pipeline."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

from diagnose_attribution import score_view
from evaluate_global_speaker_graph import official_spectral, spherical_kmeans
from evaluate_structural_models import scoring_inputs
from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2
from speakerlab.process.processor import FBank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vad-model", type=Path, required=True)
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


def compressed_segments(
    chunks: list[tuple[float, float]], labels: np.ndarray
) -> list[tuple[str, float, float]]:
    result: list[list[object]] = []
    for (start, end), cluster in zip(chunks, labels.tolist(), strict=True):
        identity = f"G{int(cluster) + 1:02d}"
        if not result:
            result.append([identity, start, end])
        elif identity == result[-1][0] and start <= float(result[-1][2]):
            result[-1][2] = end
        else:
            if start < float(result[-1][2]):
                boundary = (float(result[-1][2]) + start) / 2
                result[-1][2] = boundary
                start = boundary
            result.append([identity, start, end])
    return [(str(identity), float(start), float(end)) for identity, start, end in result]


def build_predictions(
    audio: np.ndarray,
    vad_model_path: Path,
    checkpoint: Path,
    speaker_count: int,
    batch_size: int,
) -> tuple[dict[str, list[tuple[str, float, float]]], list[list[float]], int]:
    """Reference-free inference boundary."""
    vad = pipeline(task=Tasks.voice_activity_detection, model=str(vad_model_path))
    result = vad(audio)[0]
    intervals = [
        [float(start) / 1000, float(end) / 1000]
        for start, end in result["value"]
        if end > start
    ]
    chunks: list[tuple[float, float]] = []
    for start, end in intervals:
        window_start = start
        while window_start + 1.5 < end + 0.75:
            chunks.append((window_start, min(window_start + 1.5, end)))
            window_start += 0.75
    if not chunks:
        raise ValueError("FSMN VAD emitted no speech chunks")

    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    model = ERes2NetV2(
        feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    feature_extractor = FBank(80, sample_rate=16_000, mean_nor=True)
    waveforms = [
        circle_pad(
            audio[int(round(start * 16_000)) : int(round(end * 16_000))], 24_000
        )
        for start, end in chunks
    ]
    batches = []
    for batch_start in range(0, len(waveforms), batch_size):
        values = torch.from_numpy(
            np.stack(waveforms[batch_start : batch_start + batch_size])
        ).unsqueeze(1)
        features = torch.vmap(feature_extractor)(values)
        batches.append(unit_rows(model(features).cpu().numpy().astype(np.float32)))
        completed = min(batch_start + batch_size, len(waveforms))
        print(f"vad-eres {completed}/{len(waveforms)}", flush=True)
    embeddings = np.concatenate(batches)
    clusterings = {
        "vad_eres_official_spectral": official_spectral(embeddings, speaker_count),
        "vad_eres_spherical_kmeans": spherical_kmeans(embeddings, speaker_count),
    }
    predictions = {
        name: compressed_segments(chunks, labels)
        for name, labels in clusterings.items()
    }
    return predictions, intervals, len(chunks)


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
        audio = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(
            np.float32
        ) / 32768
    raw = json.loads(args.raw.read_text())
    speaker_count = int(raw["attributionDiagnostics"]["selectedSpeakerCount"])
    predictions, intervals, chunk_count = build_predictions(
        audio, args.vad_model, args.checkpoint, speaker_count, args.batch_size
    )

    reference_masks, reference_labels, scorable, frame_count = scoring_inputs(
        raw, 0.01, 0.25
    )
    rows = []
    for name, segments in predictions.items():
        result = score_view(
            name,
            segments,
            reference_masks,
            reference_labels,
            scorable,
            0.01,
            range(frame_count),
        )
        rows.append(
            {
                "model": name,
                "accuracy": result["injective_accuracy"],
                "mapping": result["injective_mapping"],
                "hypothesisTurnCount": len(segments),
            }
        )
    rows.sort(key=lambda row: (-row["accuracy"], row["model"]))
    payload = {
        "schemaVersion": 1,
        "audio": str(args.audio),
        "raw": str(args.raw),
        "speakerCount": speaker_count,
        "vadIntervals": intervals,
        "embeddingChunkCount": chunk_count,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({**payload, "vadIntervals": f"{len(intervals)} intervals"}, indent=2))


if __name__ == "__main__":
    main()
