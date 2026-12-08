"""Extract and cache frozen YAMNet embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.paths import DATA_FEATURES
from src.preprocess import prepare_yamnet_waveform

_YAMNET = None
YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"


def load_yamnet():
    global _YAMNET
    if _YAMNET is None:
        import tensorflow_hub as hub

        _YAMNET = hub.load(YAMNET_HANDLE)
    return _YAMNET


def extract_embeddings(waveform_16k: np.ndarray) -> np.ndarray:
    """Return (n_frames, 1024) float32 embeddings for a 16 kHz waveform in [-1, 1]."""
    yamnet = load_yamnet()
    waveform = np.asarray(waveform_16k, dtype=np.float32).ravel()
    _, embeddings, _ = yamnet(waveform)
    return embeddings.numpy().astype(np.float32)


def embedding_path(
    recording_id: str,
    channel: str = "DE",
    features_dir: Path | None = None,
) -> Path:
    root = features_dir or DATA_FEATURES
    suffix = "" if channel.upper() == "DE" else f"_{channel.upper()}"
    return root / f"{recording_id}{suffix}_yamnet.npy"


def cache_embeddings_for_recording(
    recording_id: str,
    signal_48k: np.ndarray,
    sample_rate_hz: int = 48_000,
    channel: str = "DE",
    features_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    out = embedding_path(recording_id, channel=channel, features_dir=features_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        return out
    waveform = prepare_yamnet_waveform(signal_48k, sample_rate_hz=sample_rate_hz)
    features = extract_embeddings(waveform)
    np.save(out, features)
    return out


def load_cached_embeddings(
    recording_id: str,
    channel: str = "DE",
    features_dir: Path | None = None,
) -> np.ndarray:
    path = embedding_path(recording_id, channel=channel, features_dir=features_dir)
    if not path.exists():
        raise FileNotFoundError(f"Missing cached embeddings: {path}")
    return np.load(path)
