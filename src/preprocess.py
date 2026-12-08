"""Shared vibration preprocessing and framing."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from src.paths import FRAME_SECONDS, HOP_SECONDS, SAMPLE_RATE_HZ, YAMNET_SAMPLE_RATE_HZ


def demean(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    return signal - np.mean(signal)


def resample_to_rate(
    signal: np.ndarray,
    src_hz: int,
    dst_hz: int = YAMNET_SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Resample with anti-alias filtering via rational upsample/downsample."""
    src_hz = int(src_hz)
    dst_hz = int(dst_hz)
    if src_hz == dst_hz:
        return np.asarray(signal, dtype=np.float32)
    g = gcd(src_hz, dst_hz)
    up = dst_hz // g
    down = src_hz // g
    return resample_poly(np.asarray(signal, dtype=np.float32), up=up, down=down).astype(
        np.float32
    )


def resample_48k_to_16k(signal: np.ndarray) -> np.ndarray:
    """Downsample 48 kHz → 16 kHz with anti-alias filtering."""
    return resample_to_rate(signal, SAMPLE_RATE_HZ, YAMNET_SAMPLE_RATE_HZ)


def peak_normalize(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    peak = float(np.max(np.abs(signal)))
    if peak == 0.0:
        raise ValueError("Cannot peak-normalize an all-zero signal")
    return signal / peak


def to_analysis_rate(
    signal: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Demean and resample to 16 kHz (no peak normalization)."""
    return resample_to_rate(demean(signal), int(sample_rate_hz), YAMNET_SAMPLE_RATE_HZ)


def prepare_yamnet_waveform(
    signal: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Demean → 16 kHz → peak-normalize to [-1, 1] (required by YAMNet)."""
    x = to_analysis_rate(signal, sample_rate_hz=sample_rate_hz)
    return peak_normalize(x)


def frame_signal(
    signal: np.ndarray,
    sample_rate_hz: int = YAMNET_SAMPLE_RATE_HZ,
    frame_seconds: float = FRAME_SECONDS,
    hop_seconds: float = HOP_SECONDS,
) -> np.ndarray:
    """Frame with the same 0.96 s / 0.48 s grid used by YAMNet."""
    frame_len = int(round(frame_seconds * sample_rate_hz))
    hop_len = int(round(hop_seconds * sample_rate_hz))
    if signal.size < frame_len:
        raise ValueError(
            f"Signal too short for one frame: {signal.size} < {frame_len}"
        )
    starts = np.arange(0, signal.size - frame_len + 1, hop_len)
    return np.stack([signal[s : s + frame_len] for s in starts], axis=0).astype(
        np.float32
    )


def frame_rms(
    signal: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Per-frame RMS on the shared 16 kHz analysis grid (for quality filtering)."""
    x16 = to_analysis_rate(signal, sample_rate_hz=sample_rate_hz)
    frames = frame_signal(x16, sample_rate_hz=YAMNET_SAMPLE_RATE_HZ)
    return np.sqrt(np.mean(frames**2, axis=1)).astype(np.float32)
