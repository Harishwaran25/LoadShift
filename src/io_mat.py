"""Load accelerometer channels and RPM from CWRU MATLAB files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from src.bearing_geometry import LOAD_HP_TO_RPM


def _preferred_keys(keys: list[str], stem: str) -> list[str]:
    preferred = [k for k in keys if stem in k]
    return preferred if preferred else sorted(keys)


def load_mat_dict(file_path: str | Path) -> dict:
    return loadmat(Path(file_path))


def load_channel(
    file_path: str | Path, channel: str = "DE"
) -> tuple[np.ndarray, str]:
    """Return vibration array for DE / FE / BA and the MATLAB key used."""
    channel = channel.upper()
    suffix = f"_{channel}_time"
    path = Path(file_path)
    data = load_mat_dict(path)
    keys = [k for k in data if k.endswith(suffix)]
    if not keys:
        raise KeyError(f"No *{suffix} channel found in {path.name}")
    key = _preferred_keys(keys, path.stem)[0]
    signal = np.asarray(data[key], dtype=np.float32).ravel()
    if signal.size == 0:
        raise ValueError(f"Empty {channel} signal in {path.name}")
    if not np.isfinite(signal).all():
        raise ValueError(f"Non-finite samples in {path.name} ({key})")
    return signal, key


def load_drive_end(file_path: str | Path) -> tuple[np.ndarray, str]:
    return load_channel(file_path, channel="DE")


def load_rpm(file_path: str | Path, load_hp: int | None = None) -> float:
    """Read RPM from the .mat file, else fall back to CWRU load→RPM table."""
    path = Path(file_path)
    data = load_mat_dict(path)
    rpm_keys = [k for k in data if k.endswith("RPM")]
    if rpm_keys:
        key = _preferred_keys(rpm_keys, path.stem)[0]
        value = np.asarray(data[key]).astype(float).ravel()
        if value.size and np.isfinite(value[0]) and value[0] > 0:
            return float(value[0])
    if load_hp is None:
        raise ValueError(f"No RPM in {path.name} and no load_hp fallback")
    return float(LOAD_HP_TO_RPM[int(load_hp)])
