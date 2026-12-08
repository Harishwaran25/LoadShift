"""Envelope-spectrum features around bearing characteristic frequencies."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis

from src.bearing_geometry import characteristic_hz
from src.paths import SAMPLE_RATE_HZ, YAMNET_SAMPLE_RATE_HZ
from src.preprocess import frame_signal, to_analysis_rate

ANALYSIS_SR = YAMNET_SAMPLE_RATE_HZ
# Keep below Nyquist at 16 kHz (must be strictly < 8000 Hz).
BANDPASS = (500.0, 7500.0)
BAND_HALFWIDTH_HZ = 8.0
ORDER_HALFWIDTH = 0.15


def _bandpass(signal: np.ndarray, sr: int = ANALYSIS_SR) -> np.ndarray:
    lo, hi = BANDPASS
    nyq = 0.5 * sr
    b, a = butter(4, [lo / nyq, hi / nyq], btype="band")
    return filtfilt(b, a, signal).astype(np.float32)


def _envelope_spectrum(frame: np.ndarray, sr: int = ANALYSIS_SR) -> tuple[np.ndarray, np.ndarray]:
    env = np.abs(hilbert(_bandpass(frame, sr=sr)))
    env = env - np.mean(env)
    spec = np.abs(np.fft.rfft(env)) ** 2
    freqs = np.fft.rfftfreq(frame.size, d=1.0 / sr)
    return freqs, spec.astype(np.float64)


def _band_energy(freqs: np.ndarray, spec: np.ndarray, center: float, halfwidth: float) -> float:
    if center <= 0:
        return 0.0
    mask = (freqs >= center - halfwidth) & (freqs <= center + halfwidth)
    if not np.any(mask):
        return 0.0
    return float(np.sum(spec[mask]))


def _order_energy(orders: np.ndarray, spec: np.ndarray, center_order: float, halfwidth: float) -> float:
    if center_order <= 0:
        return 0.0
    mask = (orders >= center_order - halfwidth) & (orders <= center_order + halfwidth)
    if not np.any(mask):
        return 0.0
    return float(np.sum(spec[mask]))


def frame_physics_features(
    signal_48k: np.ndarray,
    rpm: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    channel: str = "DE",
    return_rms: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Per-frame physics features on demeaned 16 kHz vibration (not peak-normalized).

    Features (22):
      Hz-domain: shaft, BPFO, 2*BPFO, BPFI, 2*BPFI, BSF, 2*BSF (CWRU ball line), FTF,
                 ratios, frame RMS / PTP / kurtosis / envelope RMS
      Order-domain: BPFO, BPFI, BSF, 2*BSF, FTF orders + key ratios

    ``channel`` selects DE (6205) vs FE (6203) geometry — required for correct fault freqs.
    Note: CWRU publishes rolling-element defect frequency as **2×BSF**.
    """
    x16 = to_analysis_rate(signal_48k, sample_rate_hz=sample_rate_hz)
    frames = frame_signal(x16, sample_rate_hz=ANALYSIS_SR)
    chars = characteristic_hz(rpm, channel=channel)
    shaft = max(chars["shaft"], 1e-6)
    centers_hz = {
        "shaft": chars["shaft"],
        "bpfo": chars["bpfo"],
        "bpfo2": 2.0 * chars["bpfo"],
        "bpfi": chars["bpfi"],
        "bpfi2": 2.0 * chars["bpfi"],
        "bsf": chars["bsf"],
        "bsf2": 2.0 * chars["bsf"],
        "ftf": chars["ftf"],
    }
    centers_order = {
        "bpfo": chars["bpfo"] / shaft,
        "bpfi": chars["bpfi"] / shaft,
        "bsf": chars["bsf"] / shaft,
        "bsf2": 2.0 * chars["bsf"] / shaft,
        "ftf": chars["ftf"] / shaft,
    }

    rows = []
    rms_list = []
    for frame in frames:
        freqs, spec = _envelope_spectrum(frame, sr=ANALYSIS_SR)
        total = float(np.sum(spec)) + 1e-12
        e = {
            k: _band_energy(freqs, spec, c, BAND_HALFWIDTH_HZ) / total
            for k, c in centers_hz.items()
        }
        orders = freqs / shaft
        eo = {
            k: _order_energy(orders, spec, c, ORDER_HALFWIDTH) / total
            for k, c in centers_order.items()
        }
        bpfo, bpfi, bsf = e["bpfo"] + 1e-12, e["bpfi"] + 1e-12, e["bsf2"] + 1e-12
        env = np.abs(hilbert(_bandpass(frame)))
        frame_rms = float(np.sqrt(np.mean(frame**2)))
        rms_list.append(frame_rms)
        rows.append(
            [
                e["shaft"],
                e["bpfo"],
                e["bpfo2"],
                e["bpfi"],
                e["bpfi2"],
                e["bsf"],
                e["bsf2"],
                e["ftf"],
                bpfo / bpfi,
                bpfo / bsf,
                bpfi / bsf,
                frame_rms,
                float(np.ptp(frame)),
                float(kurtosis(frame, fisher=True, bias=False)),
                float(np.sqrt(np.mean(env**2))),
                eo["bpfo"],
                eo["bpfi"],
                eo["bsf"],
                eo["bsf2"],
                eo["ftf"],
                (eo["bpfo"] + 1e-12) / (eo["bpfi"] + 1e-12),
                (eo["bpfo"] + 1e-12) / (eo["bsf2"] + 1e-12),
            ]
        )
    feats = np.asarray(rows, dtype=np.float32)
    if return_rms:
        return feats, np.asarray(rms_list, dtype=np.float32)
    return feats
