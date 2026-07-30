#!/usr/bin/env python3
"""Extract synchronized, window-level microphone-array features."""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, action="append", required=True)
    parser.add_argument("--embedding-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if len(args.audio) < 2:
        raise ValueError("spatial features require at least two synchronized channels")
    embedding_record = np.load(args.embedding_npz, allow_pickle=False)
    starts = embedding_record["window_starts"].astype(np.float64)
    ends = embedding_record["window_ends"].astype(np.float64)
    readers = [wave.open(str(path), "rb") for path in args.audio]
    try:
        formats = {
            (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(), reader.getnframes())
            for reader in readers
        }
        if len(formats) != 1:
            raise ValueError("microphone channels do not have identical PCM formats")
        sample_rate, channel_count, sample_width, frame_count = formats.pop()
        if channel_count != 1 or sample_width != 2 or sample_rate != 16_000:
            raise ValueError("expected synchronized mono 16 kHz signed-16-bit PCM files")

        fft_size = 512
        hop_size = 256
        window = np.hanning(fft_size)
        frequencies = np.fft.rfftfreq(fft_size, 1 / sample_rate)
        band_bins = np.flatnonzero((frequencies >= 300) & (frequencies <= 3400))
        frequency_groups = [group for group in np.array_split(band_bins, 16) if len(group)]
        pairs = [
            (left, right)
            for left in range(len(readers))
            for right in range(left + 1, len(readers))
        ]
        maximum_lag = 24
        ipd_features = []
        gcc_features = []
        ild_features = []
        epsilon = np.finfo(np.float64).eps

        for window_index, (start_seconds, end_seconds) in enumerate(zip(starts, ends, strict=True)):
            first = max(0, int(round(start_seconds * sample_rate)))
            stop = min(frame_count, int(round(end_seconds * sample_rate)))
            sample_count = max(stop - first, 1)
            channels = []
            for reader in readers:
                reader.setpos(first)
                values = np.frombuffer(reader.readframes(sample_count), dtype="<i2").astype(np.float64)
                channels.append(values)
            usable = min(len(values) for values in channels)
            signals = np.stack([values[:usable] for values in channels])
            signals -= signals.mean(axis=1, keepdims=True)
            if usable < fft_size:
                signals = np.pad(signals, ((0, 0), (0, fft_size - usable)))
                usable = fft_size
            frame_starts = np.arange(0, usable - fft_size + 1, hop_size)
            frames = np.stack(
                [signals[:, offset : offset + fft_size] for offset in frame_starts]
            )
            spectra = np.fft.rfft(frames * window[None, None, :], axis=2)
            energy = np.sum(abs(spectra[:, :, band_bins]) ** 2, axis=(1, 2))
            selected_count = max(1, (len(energy) + 1) // 2)
            selected = np.argsort(-energy, kind="stable")[:selected_count]
            spectra = spectra[selected]

            ipd_by_pair = []
            gcc_by_pair = []
            for left, right in pairs:
                cross = spectra[:, left] * np.conj(spectra[:, right])
                phat = cross / np.maximum(abs(cross), epsilon)
                mean_phat = phat.mean(axis=0)
                grouped = np.asarray([mean_phat[group].mean() for group in frequency_groups])
                ipd_by_pair.append(np.concatenate([grouped.real, grouped.imag]))
                band_limited = np.zeros_like(mean_phat)
                band_limited[band_bins] = mean_phat[band_bins]
                correlation = np.fft.irfft(band_limited, n=fft_size)
                gcc_by_pair.append(
                    np.concatenate(
                        [correlation[-maximum_lag:], correlation[: maximum_lag + 1]]
                    )
                )
            channel_energy = np.mean(signals**2, axis=1)
            log_energy = np.log(np.maximum(channel_energy, epsilon))
            ipd_features.append(np.concatenate(ipd_by_pair))
            gcc_features.append(np.concatenate(gcc_by_pair))
            ild_features.append(log_energy - log_energy.mean())
            if (window_index + 1) % 250 == 0 or window_index + 1 == len(starts):
                print(f"spatial {window_index + 1}/{len(starts)}", flush=True)

        payload = {
            "ipd": np.asarray(ipd_features, dtype=np.float32),
            "gcc": np.asarray(gcc_features, dtype=np.float32),
            "ild": np.asarray(ild_features, dtype=np.float32),
            "window_owner_indices": embedding_record["window_owner_indices"],
            "window_starts": starts,
            "window_ends": ends,
        }
        if not all(np.isfinite(value).all() for value in payload.values()):
            raise ValueError("spatial feature artifact contains a non-finite value")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **payload)
    finally:
        for reader in readers:
            reader.close()


if __name__ == "__main__":
    main()
