"""Recording-level aggregation of frame probabilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Drop frames whose RMS is below this fraction of the recording median RMS.
MIN_RMS_FRAC = 0.25
# Soft floor so a low-confidence frame still contributes a little.
CONF_WEIGHT_FLOOR = 0.05


def frame_rms(features: np.ndarray) -> np.ndarray:
    """Proxy RMS from feature rows when raw frames are unavailable.

    For YAMNet / stats / physics we pass an explicit rms vector instead.
    """
    return np.linalg.norm(features, axis=1)


def quality_mask(rms: np.ndarray, min_frac: float = MIN_RMS_FRAC) -> np.ndarray:
    """Keep frames with enough energy relative to the recording median."""
    rms = np.asarray(rms, dtype=np.float64)
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    med = float(np.median(rms))
    if med <= 0:
        return np.ones(rms.size, dtype=bool)
    return rms >= (min_frac * med)


def aggregate_frame_probs(
    probs: np.ndarray,
    recording_ids: list[str] | np.ndarray,
    classes: list[str],
    frame_rms_values: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Aggregate frame probabilities per recording.

    1. Drop low-energy frames (quality filter).
    2. Weight remaining frames by prediction confidence (max class prob).
    Falls back to uniform mean if a recording has no frames left after filtering.
    """
    probs = np.asarray(probs, dtype=np.float64)
    ids = np.asarray(recording_ids)
    if frame_rms_values is None:
        frame_rms_values = np.ones(len(ids), dtype=np.float64)
    else:
        frame_rms_values = np.asarray(frame_rms_values, dtype=np.float64)

    rows = []
    for rid in pd.unique(ids):
        mask = ids == rid
        p = probs[mask]
        rms = frame_rms_values[mask]
        keep = quality_mask(rms)
        if not np.any(keep):
            keep = np.ones(p.shape[0], dtype=bool)
        p_keep = p[keep]
        conf = p_keep.max(axis=1)
        weights = np.maximum(conf, CONF_WEIGHT_FLOOR)
        weights = weights / weights.sum()
        avg = (p_keep * weights[:, None]).sum(axis=0)
        rows.append({"recording_id": rid, **{c: float(avg[i]) for i, c in enumerate(classes)}})

    out = pd.DataFrame(rows).set_index("recording_id")
    return out[classes]
