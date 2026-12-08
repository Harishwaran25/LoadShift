"""Per-snapshot health indicators and rolling trend features for IMS."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis

from src.bearing_geometry import characteristic_hz
from src.paths import IMS_RPM, IMS_SAMPLE_RATE_HZ

HI_COLUMNS = [
    "rms",
    "kurtosis",
    "crest_factor",
    "peak",
    "envelope_rms",
    "bpfo_energy",
    "bpfi_energy",
    "bsf2_energy",
    "delta_rms",
    "rms_slope",
    "kurtosis_slope",
]


def _bandpass(signal: np.ndarray, sr: int, lo: float = 500.0, hi: float | None = None) -> np.ndarray:
    hi = hi if hi is not None else min(7500.0, 0.45 * sr)
    nyq = 0.5 * sr
    b, a = butter(4, [lo / nyq, hi / nyq], btype="band")
    return filtfilt(b, a, signal).astype(np.float32)


def _band_energy(freqs: np.ndarray, spec: np.ndarray, center: float, halfwidth: float = 8.0) -> float:
    if center <= 0:
        return 0.0
    mask = (freqs >= center - halfwidth) & (freqs <= center + halfwidth)
    if not np.any(mask):
        return 0.0
    return float(np.sum(spec[mask]))


def snapshot_health_indicators(
    signal: np.ndarray,
    sample_rate_hz: int = IMS_SAMPLE_RATE_HZ,
    rpm: float = IMS_RPM,
    channel: str = "IMS",
) -> dict[str, float]:
    """Compute scalar HIs for one 1-second IMS snapshot."""
    x = np.asarray(signal, dtype=np.float64)
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x**2)) + 1e-12)
    peak = float(np.max(np.abs(x)))
    kurt = float(kurtosis(x, fisher=True, bias=False))
    crest = peak / rms

    env = np.abs(hilbert(_bandpass(x.astype(np.float32), sample_rate_hz)))
    env = env - np.mean(env)
    env_rms = float(np.sqrt(np.mean(env**2)))
    spec = np.abs(np.fft.rfft(env)) ** 2
    freqs = np.fft.rfftfreq(env.size, d=1.0 / sample_rate_hz)
    total = float(np.sum(spec)) + 1e-12
    chars = characteristic_hz(rpm, channel=channel)
    bpfo = _band_energy(freqs, spec, chars["bpfo"]) / total
    bpfi = _band_energy(freqs, spec, chars["bpfi"]) / total
    bsf2 = _band_energy(freqs, spec, 2.0 * chars["bsf"]) / total

    return {
        "rms": rms,
        "kurtosis": kurt,
        "crest_factor": crest,
        "peak": peak,
        "envelope_rms": env_rms,
        "bpfo_energy": bpfo,
        "bpfi_energy": bpfi,
        "bsf2_energy": bsf2,
    }


def add_trend_features(
    rows: list[dict],
    window: int = 12,
) -> list[dict]:
    """
    Append delta_rms and slopes over the trailing ``window`` snapshots.

    Window of 12 ≈ 2 hours at a 10-minute sampling interval.
    """
    out = []
    rms_hist: list[float] = []
    kurt_hist: list[float] = []
    for i, row in enumerate(rows):
        rms_hist.append(float(row["rms"]))
        kurt_hist.append(float(row["kurtosis"]))
        delta = 0.0 if i == 0 else rms_hist[-1] - rms_hist[-2]
        if len(rms_hist) >= 2:
            w = min(window, len(rms_hist))
            xs = np.arange(w, dtype=np.float64)
            rms_slope = float(np.polyfit(xs, np.asarray(rms_hist[-w:]), 1)[0])
            kurt_slope = float(np.polyfit(xs, np.asarray(kurt_hist[-w:]), 1)[0])
        else:
            rms_slope = 0.0
            kurt_slope = 0.0
        enriched = dict(row)
        enriched["delta_rms"] = delta
        enriched["rms_slope"] = rms_slope
        enriched["kurtosis_slope"] = kurt_slope
        out.append(enriched)
    return out
