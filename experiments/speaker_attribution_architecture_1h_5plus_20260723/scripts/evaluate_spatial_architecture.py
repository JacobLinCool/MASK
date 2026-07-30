#!/usr/bin/env python3
"""Evaluate threshold-free spatial/acoustic speaker attribution on a mic array.

Prediction consumes synchronized PCM channels, aligned MOSS segments, and reference-free
model traces. RTTM-derived turns are read only after all predictions have been built.
"""

from __future__ import annotations

import argparse
import json
import math
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from diagnose_attribution import rasterize, score_view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, action="append", required=True)
    parser.add_argument("--audio", type=Path, action="append", required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--features-output", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frame-step", type=float, default=0.01)
    parser.add_argument("--collar", type=float, default=0.25)
    return parser.parse_args()


def stable_vote(values: list[str]) -> str:
    counts = Counter(values)
    maximum = max(counts.values())
    tied = {value for value, count in counts.items() if count == maximum}
    return next(value for value in values if value in tied)


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, np.finfo(np.float64).eps)


def extract_spatial_features(
    audio_paths: list[Path], turns: list[dict[str, object]]
) -> dict[str, np.ndarray]:
    if len(audio_paths) < 2:
        raise ValueError("spatial architecture requires at least two synchronized channels")
    readers = [wave.open(str(path), "rb") for path in audio_paths]
    try:
        formats = {
            (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(), reader.getnframes())
            for reader in readers
        }
        if len(formats) != 1:
            raise ValueError("microphone channels do not share one PCM format")
        sample_rate, channels, sample_width, total_frames = formats.pop()
        if channels != 1 or sample_width != 2:
            raise ValueError("expected mono signed-16-bit PCM channel files")

        frame_length = 512
        hop_length = 256
        frequency_bins = np.flatnonzero(
            (np.fft.rfftfreq(frame_length, 1 / sample_rate) >= 300)
            & (np.fft.rfftfreq(frame_length, 1 / sample_rate) <= 3400)
        )
        pairs = [
            (left, right)
            for left in range(len(readers))
            for right in range(left + 1, len(readers))
        ]
        window = np.hanning(frame_length)
        maximum_lag = 24
        ipd_rows: list[np.ndarray] = []
        gcc_rows: list[np.ndarray] = []
        ild_rows: list[np.ndarray] = []

        for turn in turns:
            first = max(0, int(math.floor(float(turn["start"]) * sample_rate)))
            stop = min(total_frames, int(math.ceil(float(turn["end"]) * sample_rate)))
            count = max(stop - first, 1)
            signals = []
            for reader in readers:
                reader.setpos(first)
                values = np.frombuffer(reader.readframes(count), dtype="<i2").astype(np.float64)
                signals.append(values)
            usable = min(len(values) for values in signals)
            signal = np.stack([values[:usable] for values in signals])
            signal -= signal.mean(axis=1, keepdims=True)
            if usable < frame_length:
                signal = np.pad(signal, ((0, 0), (0, frame_length - usable)))
                usable = frame_length
            frame_starts = np.arange(0, usable - frame_length + 1, hop_length)
            frames = np.stack(
                [signal[:, start : start + frame_length] for start in frame_starts], axis=0
            )
            spectra = np.fft.rfft(frames * window[None, None, :], axis=2)
            frame_energy = np.sum(np.abs(spectra[:, :, frequency_bins]) ** 2, axis=(1, 2))
            selected_count = max(1, math.ceil(len(frame_energy) / 2))
            selected = np.argsort(-frame_energy, kind="stable")[:selected_count]
            selected_spectra = spectra[selected]

            pair_ipd = []
            pair_gcc = []
            epsilon = np.finfo(np.float64).eps
            for left, right in pairs:
                cross = selected_spectra[:, left] * np.conj(selected_spectra[:, right])
                phat = cross / np.maximum(np.abs(cross), epsilon)
                mean_phat = phat.mean(axis=0)
                band = mean_phat[frequency_bins]
                pair_ipd.append(np.concatenate([band.real, band.imag]))
                band_limited = np.zeros_like(mean_phat)
                band_limited[frequency_bins] = band
                correlation = np.fft.irfft(band_limited, n=frame_length)
                pair_gcc.append(
                    np.concatenate(
                        [correlation[-maximum_lag:], correlation[: maximum_lag + 1]]
                    )
                )
            channel_energy = np.mean(signal**2, axis=1)
            log_energy = np.log(np.maximum(channel_energy, epsilon))
            ipd_rows.append(np.concatenate(pair_ipd))
            gcc_rows.append(np.concatenate(pair_gcc))
            ild_rows.append(log_energy - log_energy.mean())
        return {
            "ipd": np.stack(ipd_rows),
            "gcc": np.stack(gcc_rows),
            "ild": np.stack(ild_rows),
        }
    finally:
        for reader in readers:
            reader.close()


def classify_with_prototypes(
    features: np.ndarray,
    labels: list[str],
    seed_labels: list[str],
    durations: np.ndarray,
    groups: np.ndarray,
    refine: bool,
) -> tuple[list[str], np.ndarray]:
    features = unit_rows(features)
    predicted = list(seed_labels)
    scores = np.zeros((len(features), len(labels)), dtype=np.float64)
    for group in sorted(set(groups.tolist())):
        in_group = groups == group
        group_indexes = np.flatnonzero(in_group)
        assignments = np.array([labels.index(seed_labels[index]) for index in group_indexes])
        iterations = 20 if refine else 1
        for _ in range(iterations):
            prototypes = []
            for label_index in range(len(labels)):
                members = group_indexes[assignments == label_index]
                if len(members) == 0:
                    members = group_indexes[
                        np.array([seed_labels[index] == labels[label_index] for index in group_indexes])
                    ]
                prototypes.append(
                    np.average(features[members], axis=0, weights=durations[members])
                )
            prototype_matrix = unit_rows(np.stack(prototypes))
            group_scores = features[group_indexes] @ prototype_matrix.T
            updated = np.argmax(group_scores, axis=1)
            scores[group_indexes] = group_scores
            if not refine or np.array_equal(updated, assignments):
                assignments = updated
                break
            assignments = updated
        for offset, index in enumerate(group_indexes):
            predicted[index] = labels[int(assignments[offset])]
    return predicted, scores


def rank_rows(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.float64)
    for row in range(len(scores)):
        ranks[row, order[row]] = np.arange(scores.shape[1], dtype=np.float64)
    return ranks


def build_predictions(
    raws: list[dict[str, object]],
    transcript: dict[str, object],
    spatial: dict[str, np.ndarray],
) -> dict[str, list[str]]:
    """Reference-free prediction boundary. Do not add RTTM inputs to this function."""
    turns_by_channel = [raw["hypothesisTurns"] for raw in raws]
    evidence_by_channel = [raw["attributionEvidence"] for raw in raws]
    turns = turns_by_channel[0]
    segment_count = len(turns)
    if any(len(channel_turns) != segment_count for channel_turns in turns_by_channel):
        raise ValueError("channel traces have different segment counts")
    if any(len(values) != segment_count for values in spatial.values()):
        raise ValueError("spatial features are not aligned with attribution turns")
    transcript_segments = transcript["segments"]
    if len(transcript_segments) != segment_count:
        raise ValueError("transcript and attribution trace have different segment counts")
    for channel_turns in turns_by_channel[1:]:
        if any(
            (turn["start"], turn["end"]) != (base["start"], base["end"])
            for turn, base in zip(channel_turns, turns, strict=True)
        ):
            raise ValueError("channel traces are not time-aligned")

    labels = sorted({turn["speakerId"] for turn in turns})
    final_views = [[turn["speakerId"] for turn in channel] for channel in turns_by_channel]
    seed_labels = [
        stable_vote([view[index] for view in final_views]) for index in range(segment_count)
    ]
    durations = np.array([float(turn["end"]) - float(turn["start"]) for turn in turns])
    chunk_groups = np.array([int(segment["chunkIndex"]) for segment in transcript_segments])
    global_groups = np.zeros(segment_count, dtype=np.int64)
    predictions: dict[str, list[str]] = {"multichannel_final_plurality": seed_labels}

    acoustic_scores = np.array(
        [
            [
                [float(item["acousticSimilarityBySpeaker"][label]) for label in labels]
                for item in evidence
            ]
            for evidence in evidence_by_channel
        ]
    ).mean(axis=0)
    score_sets: dict[str, np.ndarray] = {}
    feature_sets = {
        "ipd": spatial["ipd"],
        "gcc": spatial["gcc"],
        "ild": spatial["ild"],
        "ipd_gcc": np.concatenate(
            [unit_rows(spatial["ipd"]), unit_rows(spatial["gcc"])], axis=1
        ),
        "all_spatial": np.concatenate(
            [
                unit_rows(spatial["ipd"]),
                unit_rows(spatial["gcc"]),
                unit_rows(spatial["ild"]),
            ],
            axis=1,
        ),
    }
    for feature_name, features in feature_sets.items():
        for scope_name, groups in (("chunk", chunk_groups), ("global", global_groups)):
            for refine in (False, True):
                refinement_name = "kmeans" if refine else "prototype"
                name = f"spatial_{feature_name}_{scope_name}_{refinement_name}"
                predicted, scores = classify_with_prototypes(
                    features, labels, seed_labels, durations, groups, refine
                )
                predictions[name] = predicted
                score_sets[name] = scores
                predictions[f"{name}_with_seed"] = [
                    stable_vote([predicted[index], seed_labels[index], predicted[index]])
                    for index in range(segment_count)
                ]

    # Equal-weight Borda fusion joins independent acoustic and spatial orderings without
    # assuming that their raw scores are calibrated to the same scale.
    acoustic_ranks = rank_rows(acoustic_scores)
    for name, spatial_scores in score_sets.items():
        fused_ranks = acoustic_ranks + rank_rows(spatial_scores)
        predictions[f"joint_borda_{name}"] = [
            labels[int(index)] for index in np.argmin(fused_ranks, axis=1)
        ]
        spatial_identity = predictions[name]
        acoustic_identity = [labels[int(index)] for index in np.argmax(acoustic_scores, axis=1)]
        predictions[f"joint_vote_{name}"] = [
            stable_vote(
                [seed_labels[index], spatial_identity[index], acoustic_identity[index]]
            )
            for index in range(segment_count)
        ]
    return predictions


def scoring_inputs(
    raw: dict[str, object], frame_step: float, collar: float
) -> tuple[list[int], list[str], list[bool], int]:
    duration = float(raw["limitSeconds"])
    frame_count = int(duration // frame_step)
    references = [
        (segment["speakerId"], float(segment["start"]), float(segment["end"]))
        for segment in raw["referenceSegments"]
    ]
    labels = sorted({label for label, _, _ in references})
    masks = rasterize(references, labels, frame_count, frame_step)
    scorable = [True] * frame_count
    half = collar / 2
    for _, start, end in references:
        for boundary in (start, end):
            first = max(0, int((boundary - half) // frame_step))
            stop = min(frame_count, math.ceil((boundary + half) / frame_step))
            for frame in range(first, stop):
                scorable[frame] = False
    return masks, labels, scorable, frame_count


def main() -> None:
    args = parse_args()
    raws = [json.loads(path.read_text()) for path in args.raw]
    transcript = json.loads(args.transcript.read_text())
    spatial = extract_spatial_features(args.audio, raws[0]["hypothesisTurns"])
    if args.features_output:
        args.features_output.parent.mkdir(parents=True, exist_ok=True)
        if args.features_output.exists():
            raise FileExistsError(args.features_output)
        np.savez_compressed(args.features_output, **spatial)
    predictions = build_predictions(raws, transcript, spatial)
    reference_masks, reference_labels, scorable, frame_count = scoring_inputs(
        raws[0], args.frame_step, args.collar
    )
    turns = raws[0]["hypothesisTurns"]
    rows = []
    for name, identities in predictions.items():
        segments = [
            (identities[index], float(turn["start"]), float(turn["end"]))
            for index, turn in enumerate(turns)
        ]
        result = score_view(
            name,
            segments,
            reference_masks,
            reference_labels,
            scorable,
            args.frame_step,
            range(frame_count),
        )
        rows.append(
            {
                "model": name,
                "accuracy": result["injective_accuracy"],
                "mapping": result["injective_mapping"],
            }
        )
    rows.sort(key=lambda row: (-row["accuracy"], row["model"]))
    encoded = json.dumps(rows, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as handle:
            handle.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
