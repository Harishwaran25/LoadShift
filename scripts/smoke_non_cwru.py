#!/usr/bin/env python3
"""
Non-CWRU smoke test.

1) Synthesize a vibration-like signal with outer-race impulses at BPFO.
2) Check that physics envelope features peak at BPFO (not BPFI/BSF).
3) Optionally score the synthetic clip with the trained physics LOLO model.

This does not claim cross-dataset accuracy; it verifies the physics path
still behaves outside CWRU file packaging.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bearing_geometry import characteristic_hz  # noqa: E402
from src.features_physics import frame_physics_features  # noqa: E402
from src.preprocess import resample_48k_to_16k  # noqa: E402


def synthesize_bpfo_signal(
    seconds: float = 5.0,
    sr: int = 48_000,
    rpm: float = 1797.0,
    snr_db: float = 6.0,
) -> np.ndarray:
    n = int(seconds * sr)
    t = np.arange(n) / sr
    chars = characteristic_hz(rpm)
    bpfo = chars["bpfo"]
    # Carrier + periodic impulses at BPFO (outer-race style)
    carrier = 0.15 * np.sin(2 * np.pi * 3000 * t)
    impulse = np.zeros(n, dtype=np.float64)
    period = 1.0 / bpfo
    centers = np.arange(0.05, seconds - 0.05, period)
    for c in centers:
        i0 = int(c * sr)
        width = int(0.002 * sr)
        idx = np.arange(max(0, i0 - width), min(n, i0 + width))
        impulse[idx] += np.exp(-0.5 * ((idx - i0) / (0.0004 * sr)) ** 2)
    signal = carrier + 1.2 * impulse
    noise = np.random.default_rng(0).normal(0, 1, n)
    sig_pow = np.mean(signal**2) + 1e-12
    noise_pow = np.mean(noise**2)
    scale = np.sqrt(sig_pow / (noise_pow * 10 ** (snr_db / 10)))
    out = (signal + scale * noise).astype(np.float32)
    return out


def main() -> int:
    rpm = 1797.0
    sig48 = synthesize_bpfo_signal(rpm=rpm)
    feats = frame_physics_features(sig48, rpm=rpm, sample_rate_hz=48_000, channel="DE")
    # Feature layout: shaft, bpfo, bpfo2, bpfi, bpfi2, bsf, bsf2, ftf, ...
    mean = feats.mean(axis=0)
    names = ["shaft", "bpfo", "bpfo2", "bpfi", "bpfi2", "bsf", "bsf2", "ftf"]
    band = {n: float(mean[i]) for i, n in enumerate(names)}
    print("Synthetic BPFO smoke test")
    print(f"  rpm={rpm:.1f}  frames={feats.shape[0]}  16k_len={resample_48k_to_16k(sig48).size}")
    print("  mean envelope-band energies:")
    for n in names:
        print(f"    {n:6s}: {band[n]:.5f}")

    fault_bands = ["bpfo", "bpfi", "bsf2"]
    winner = max(fault_bands, key=lambda k: band[k])
    ok = winner == "bpfo" and band["bpfo"] > band["bpfi"] and band["bpfo"] > band["bsf2"]
    print(f"  dominant fault band: {winner}  pass={ok}")

    # Optional: run trained physics model if present
    try:
        from src.predict import predict_file
        from src.paths import MODELS_DIR

        bundle = (
            MODELS_DIR
            / "leave_one_load"
            / "DE"
            / "physics"
            / "round_1"
            / "bundle.joblib"
        )
        if bundle.exists():
            tmp = ROOT / "data" / "features" / "_synthetic_bpfo.npy"
            # predict_file expects .mat; score features directly instead
            import joblib
            from sklearn.preprocessing import LabelEncoder

            b = joblib.load(bundle)
            probs = b["classifier"].predict_proba(b["scaler"].transform(feats)).mean(0)
            classes = list(b["label_encoder"].classes_)
            pred = classes[int(np.argmax(probs))]
            print(
                "  trained physics model on synthetic clip → "
                f"{pred} (scores: "
                + ", ".join(f"{c}={probs[i]:.3f}" for i, c in enumerate(classes))
                + ")"
            )
            print(
                "  note: CWRU-trained head may not transfer; physics feature peak is the smoke check."
            )
        else:
            print("  (no trained physics bundle yet; feature check only)")
    except Exception as exc:  # noqa: BLE001
        print(f"  optional model score skipped: {exc}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
