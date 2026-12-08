"""Hand-crafted vibration frame statistics (matched framing, no peak norm)."""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from src.paths import SAMPLE_RATE_HZ, YAMNET_SAMPLE_RATE_HZ
from src.preprocess import frame_signal, to_analysis_rate

BANDS_HZ = [
    (0, 500),
    (500, 2000),
    (2000, 4000),
    (4000, 8000),
]


def _band_energies(frame: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    spectrum = np.abs(np.fft.rfft(frame)) ** 2
    freqs = np.fft.rfftfreq(frame.size, d=1.0 / sample_rate_hz)
    total = float(np.sum(spectrum)) + 1e-12
    energies = []
    for lo, hi in BANDS_HZ:
        mask = (freqs >= lo) & (freqs < hi)
        energies.append(float(np.sum(spectrum[mask])) / total)
    return np.asarray(energies, dtype=np.float32)


def frame_baseline_features(
    signal_48k: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    return_rms: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Per-frame stats on demeaned 16 kHz vibration (same frame/hop as YAMNet).

    Features: RMS, peak-to-peak, kurtosis, four normalized band energies.
    """
    x16 = to_analysis_rate(signal_48k, sample_rate_hz=sample_rate_hz)
    frames = frame_signal(x16, sample_rate_hz=YAMNET_SAMPLE_RATE_HZ)
    rows = []
    rms_list = []
    for frame in frames:
        rms = float(np.sqrt(np.mean(frame**2)))
        rms_list.append(rms)
        ptp = float(np.ptp(frame))
        kurt = float(kurtosis(frame, fisher=True, bias=False))
        bands = _band_energies(frame, sample_rate_hz=YAMNET_SAMPLE_RATE_HZ)
        rows.append(np.concatenate(([rms, ptp, kurt], bands)))
    feats = np.asarray(rows, dtype=np.float32)
    if return_rms:
        return feats, np.asarray(rms_list, dtype=np.float32)
    return feats
