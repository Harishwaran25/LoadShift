#!/usr/bin/env python3
"""
Streaming-shaped latency bench (deployment reality check).

Feeds overlapping 0.96 s buffers (0.48 s hop) through physics and stats
feature extractors + a trained logistic head. YAMNet is timed only if
TensorFlow Hub load succeeds (optional; slow cold-start).

Writes reports/streaming_latency.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features_baseline import frame_baseline_features  # noqa: E402
from src.features_physics import frame_physics_features  # noqa: E402
from src.io_mat import load_channel, load_rpm  # noqa: E402
from src.paths import (  # noqa: E402
    DATA_RAW,
    FRAME_SECONDS,
    HOP_SECONDS,
    METADATA_CSV,
    MODELS_DIR,
    REPORTS_DIR,
    SAMPLE_RATE_HZ,
)
from src.preprocess import to_analysis_rate  # noqa: E402

ANALYSIS_SR = 16_000
FRAME_LEN = int(FRAME_SECONDS * ANALYSIS_SR)
HOP_LEN = int(HOP_SECONDS * ANALYSIS_SR)


def _load_bundle(model_name: str, round_id: int = 1):
    path = (
        MODELS_DIR
        / "leave_one_load"
        / "DE"
        / model_name
        / f"round_{round_id}"
        / "bundle.joblib"
    )
    return joblib.load(path)


def bench_model(model_name: str, signal_48k: np.ndarray, rpm: float, n_warmup: int = 2) -> dict:
    bundle = _load_bundle(model_name)
    scaler, clf = bundle["scaler"], bundle["classifier"]
    x16 = to_analysis_rate(signal_48k, sample_rate_hz=SAMPLE_RATE_HZ)

    # Build buffer list (streaming style)
    buffers = []
    for start in range(0, max(0, x16.size - FRAME_LEN + 1), HOP_LEN):
        # reconstruct a short 48k-ish chunk by upsampling isn't needed —
        # feature fns expect 48k; feed original with matching window.
        # Use 48k window of equivalent duration instead.
        start_48 = int(start * 3)
        end_48 = start_48 + int(FRAME_SECONDS * SAMPLE_RATE_HZ)
        if end_48 > signal_48k.size:
            break
        buffers.append(signal_48k[start_48:end_48])
    if not buffers:
        raise RuntimeError("Signal too short for one streaming buffer")

    def run_one(buf: np.ndarray):
        if model_name == "physics":
            feats, _ = frame_physics_features(
                buf, rpm=rpm, sample_rate_hz=SAMPLE_RATE_HZ, channel="DE", return_rms=True
            )
        elif model_name == "stats":
            feats, _ = frame_baseline_features(
                buf, sample_rate_hz=SAMPLE_RATE_HZ, return_rms=True
            )
        else:
            raise ValueError(model_name)
        # Single-frame head
        clf.predict_proba(scaler.transform(feats[:1]))

    for buf in buffers[:n_warmup]:
        run_one(buf)

    times = []
    for buf in buffers:
        t0 = time.perf_counter()
        run_one(buf)
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times)
    return {
        "model_name": model_name,
        "n_buffers": int(arr.size),
        "hop_seconds": HOP_SECONDS,
        "frame_seconds": FRAME_SECONDS,
        "ms_per_buffer_mean": float(arr.mean()),
        "ms_per_buffer_p95": float(np.quantile(arr, 0.95)),
        "realtime_factor": float(HOP_SECONDS * 1000.0 / arr.mean()) if arr.mean() else None,
        "meets_realtime": bool(arr.mean() < HOP_SECONDS * 1000.0),
    }


def main() -> int:
    meta = pd.read_csv(METADATA_CSV)
    row = meta.iloc[0]
    path = DATA_RAW / str(row["file_name"])
    signal, _ = load_channel(path, channel="DE")
    rpm = load_rpm(path, load_hp=int(row["load_hp"]))

    results = []
    for model_name in ["physics", "stats"]:
        print(f"Bench {model_name}...")
        results.append(bench_model(model_name, signal, rpm))

    # Optional YAMNet single-buffer cold/warm note (not full stream)
    yamnet_note = None
    try:
        from src.features_yamnet import extract_embeddings
        from src.preprocess import prepare_yamnet_waveform

        buf = signal[: int(FRAME_SECONDS * SAMPLE_RATE_HZ)]
        wave = prepare_yamnet_waveform(buf)
        t0 = time.perf_counter()
        extract_embeddings(wave)
        warm_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        extract_embeddings(wave)
        warm2_ms = (time.perf_counter() - t0) * 1000.0
        yamnet_note = {
            "model_name": "yamnet",
            "ms_first_call": float(warm_ms),
            "ms_second_call": float(warm2_ms),
            "meets_realtime_second_call": bool(warm2_ms < HOP_SECONDS * 1000.0),
            "note": "Includes TF graph; cold start dominated by Hub model load if not cached.",
        }
        print(f"YAMNet buffer: first={warm_ms:.1f}ms second={warm2_ms:.1f}ms")
    except Exception as exc:  # noqa: BLE001
        yamnet_note = {"error": str(exc)}

    payload = {
        "recording_id": str(row["recording_id"]),
        "stream": results,
        "yamnet_single_buffer": yamnet_note,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "streaming_latency.json").write_text(json.dumps(payload, indent=2))
    for r in results:
        print(
            f"  {r['model_name']}: mean={r['ms_per_buffer_mean']:.2f}ms "
            f"p95={r['ms_per_buffer_p95']:.2f}ms realtime_x={r['realtime_factor']:.1f} "
            f"ok={r['meets_realtime']}"
        )
    print(f"Wrote {REPORTS_DIR / 'streaming_latency.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
