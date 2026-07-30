"""Frozen WavLM convolution timing shared by labels, caching, and RTTM export."""

from __future__ import annotations


SAMPLE_RATE_HZ = 16000
WAVLM_CONV_KERNEL = (10, 3, 3, 3, 3, 2, 2)
WAVLM_CONV_STRIDE = (5, 2, 2, 2, 2, 2, 2)


def feature_frame_count(sample_count: int) -> int:
    count = sample_count
    for kernel, stride in zip(WAVLM_CONV_KERNEL, WAVLM_CONV_STRIDE, strict=True):
        count = (count - kernel) // stride + 1
    if count < 1:
        raise ValueError("audio is shorter than the WavLM receptive field")
    return count


def receptive_field_samples() -> tuple[int, int]:
    receptive_field = 1
    jump = 1
    for kernel, stride in zip(WAVLM_CONV_KERNEL, WAVLM_CONV_STRIDE, strict=True):
        receptive_field += (kernel - 1) * jump
        jump *= stride
    return receptive_field, jump


def frame_centers(duration_seconds: float) -> tuple[float, ...]:
    sample_count = round(duration_seconds * SAMPLE_RATE_HZ)
    count = feature_frame_count(sample_count)
    receptive_field, jump = receptive_field_samples()
    first_center = (receptive_field - 1) / (2 * SAMPLE_RATE_HZ)
    step = jump / SAMPLE_RATE_HZ
    return tuple(first_center + frame * step for frame in range(count))
