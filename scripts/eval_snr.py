#!/usr/bin/env python3
"""
SNR degradation check on leave-one-load DE models.

Adds white Gaussian noise to each held-out recording and re-scores
yamnet / physics / stats. Writes reports/snr_robustness.json + .csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features_baseline import frame_baseline_features  # noqa: E402
from src.features_physics import frame_physics_features  # noqa: E402
from src.features_yamnet import extract_embeddings  # noqa: E402
from src.io_mat import load_channel, load_rpm  # noqa: E402
from src.paths import DATA_RAW, LABELS, METADATA_CSV, MODELS_DIR, REPORTS_DIR  # noqa: E402
from src.preprocess import frame_rms, prepare_yamnet_waveform  # noqa: E402
from src.voting import aggregate_frame_probs  # noqa: E402

SNR_DB_LEVELS = [None, 20, 10, 5, 0, -5]
MODELS = ["yamnet", "physics", "stats"]
RNG = np.random.default_rng(0)


def add_noise(signal: np.ndarray, snr_db: float | None) -> np.ndarray:
    if snr_db is None:
        return signal.astype(np.float32)
    x = signal.astype(np.float64)
    power = float(np.mean(x**2)) + 1e-12
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = RNG.normal(0.0, np.sqrt(noise_power), size=x.shape)
    return (x + noise).astype(np.float32)


def predict_noisy(
    row: pd.Series,
    model_name: str,
    snr_db: float | None,
) -> dict:
    load_hp = int(row["load_hp"])
    round_id = load_hp + 1
    bundle_path = (
        MODELS_DIR
        / "leave_one_load"
        / "DE"
        / model_name
        / f"round_{round_id}"
        / "bundle.joblib"
    )
    bundle = joblib.load(bundle_path)
    scaler, clf, encoder = bundle["scaler"], bundle["classifier"], bundle["label_encoder"]
    classes = list(encoder.classes_)

    path = DATA_RAW / str(row["file_name"])
    signal, _ = load_channel(path, channel="DE")
    signal = add_noise(signal, snr_db)
    sr = int(row["sample_rate_hz"])
    rpm = load_rpm(path, load_hp=load_hp)

    if model_name == "yamnet":
        waveform = prepare_yamnet_waveform(signal, sample_rate_hz=sr)
        features = extract_embeddings(waveform)
        rms = frame_rms(signal, sample_rate_hz=sr)
        if rms.shape[0] != features.shape[0]:
            rms = np.ones(features.shape[0], dtype=np.float32)
    elif model_name == "physics":
        features, rms = frame_physics_features(
            signal, rpm=rpm, sample_rate_hz=sr, channel="DE", return_rms=True
        )
    else:
        features, rms = frame_baseline_features(
            signal, sample_rate_hz=sr, return_rms=True
        )

    frame_probs = clf.predict_proba(scaler.transform(features))
    avg = aggregate_frame_probs(
        frame_probs, ["rec"] * frame_probs.shape[0], classes, rms
    )
    pred = str(avg.loc["rec"].idxmax())
    true = str(row["class_label"])
    return {
        "recording_id": str(row["recording_id"]),
        "model_name": model_name,
        "snr_db": "clean" if snr_db is None else snr_db,
        "true_label": true,
        "pred_label": pred,
        "correct": pred == true,
        "confidence": float(avg.loc["rec"].max()),
    }


def main() -> int:
    meta = pd.read_csv(METADATA_CSV)
    rows = []
    for snr in SNR_DB_LEVELS:
        label = "clean" if snr is None else f"{snr} dB"
        print(f"SNR={label} ...")
        for model_name in MODELS:
            for _, row in meta.iterrows():
                rows.append(predict_noisy(row, model_name, snr))

    df = pd.DataFrame(rows)
    summary = []
    for snr in df["snr_db"].unique():
        for model_name in MODELS:
            sub = df[(df["snr_db"] == snr) & (df["model_name"] == model_name)]
            summary.append(
                {
                    "snr_db": snr,
                    "model_name": model_name,
                    "correct": int(sub["correct"].sum()),
                    "total": int(len(sub)),
                    "accuracy": float(sub["correct"].mean()),
                }
            )
    summary_df = pd.DataFrame(summary)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS_DIR / "snr_predictions.csv", index=False)
    summary_df.to_csv(REPORTS_DIR / "snr_robustness.csv", index=False)
    payload = {
        "levels": summary_df.to_dict(orient="records"),
        "note": "White Gaussian noise added to raw DE channel; leave-one-load DE models.",
    }
    (REPORTS_DIR / "snr_robustness.json").write_text(json.dumps(payload, indent=2))
    print(summary_df.to_string(index=False))
    print(f"Wrote {REPORTS_DIR / 'snr_robustness.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
