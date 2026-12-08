"""CLI: predict bearing condition from a CWRU .mat file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.abstain import (
    DEFAULT_ABSTAIN_THRESHOLD,
    DEFAULT_MIN_MARGIN,
    apply_abstain,
)
from src.features_baseline import frame_baseline_features
from src.features_physics import frame_physics_features
from src.features_yamnet import extract_embeddings, load_cached_embeddings
from src.io_mat import load_channel, load_rpm
from src.paths import LABELS, METADATA_CSV, MODELS_DIR, SAMPLE_RATE_HZ
from src.preprocess import frame_rms, prepare_yamnet_waveform
from src.voting import aggregate_frame_probs


def _resolve_round(load_hp: int | None, round_id: int | None, protocol: str) -> int:
    if round_id is not None:
        return round_id
    if protocol == "leave_one_load" and load_hp is not None:
        return int(load_hp) + 1
    raise ValueError("Provide --round (and/or --load-hp for leave_one_load)")


def _lookup_row(file_path: Path, metadata_path: Path) -> pd.Series | None:
    if not metadata_path.exists():
        return None
    meta = pd.read_csv(metadata_path)
    match = meta[meta["file_name"] == file_path.name]
    if match.empty:
        match = meta[meta["recording_id"].astype(str) == file_path.stem]
    if match.empty:
        return None
    return match.iloc[0]


def predict_file(
    file_path: Path,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    model_name: str = "yamnet",
    protocol: str = "leave_one_load",
    channel: str = "DE",
    round_id: int | None = None,
    load_hp: int | None = None,
    recording_id: str | None = None,
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
    models_dir: Path = MODELS_DIR,
    metadata_path: Path = METADATA_CSV,
) -> dict:
    row = _lookup_row(file_path, metadata_path)
    if load_hp is None and row is not None:
        load_hp = int(row["load_hp"])
    if recording_id is None and row is not None:
        recording_id = str(row["recording_id"])
    if row is not None and "fault_size_in" in row and protocol == "leave_one_severity":
        # Map size to round index among positive sizes
        sizes = sorted(
            {
                float(x)
                for x in pd.read_csv(metadata_path)["fault_size_in"].unique()
                if float(x) > 0
            }
        )
        size = float(row["fault_size_in"])
        if round_id is None and size in sizes:
            round_id = sizes.index(size) + 1

    rid = _resolve_round(load_hp, round_id, protocol)
    bundle_path = (
        models_dir / protocol / channel.upper() / model_name / f"round_{rid}" / "bundle.joblib"
    )
    # Legacy fallback
    if not bundle_path.exists() and protocol == "leave_one_load" and channel.upper() == "DE":
        legacy = models_dir / model_name / f"round_{rid}" / "bundle.joblib"
        if legacy.exists():
            bundle_path = legacy
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Missing model bundle at {bundle_path}. Run scripts/run_pipeline.py first."
        )
    bundle = joblib.load(bundle_path)
    scaler = bundle["scaler"]
    clf = bundle["classifier"]
    encoder = bundle["label_encoder"]
    classes = list(encoder.classes_)

    signal, ch_key = load_channel(file_path, channel=channel)
    rpm = load_rpm(file_path, load_hp=load_hp if load_hp is not None else 0)

    rms = frame_rms(signal, sample_rate_hz=sample_rate_hz)
    if model_name == "yamnet":
        if recording_id:
            try:
                features = load_cached_embeddings(recording_id, channel=channel)
            except FileNotFoundError:
                waveform = prepare_yamnet_waveform(signal, sample_rate_hz=sample_rate_hz)
                features = extract_embeddings(waveform)
        else:
            waveform = prepare_yamnet_waveform(signal, sample_rate_hz=sample_rate_hz)
            features = extract_embeddings(waveform)
        if rms.shape[0] != features.shape[0]:
            rms = np.ones(features.shape[0], dtype=np.float32)
    elif model_name in ("stats", "baseline"):
        features, rms = frame_baseline_features(
            signal, sample_rate_hz=sample_rate_hz, return_rms=True
        )
    elif model_name == "physics":
        features, rms = frame_physics_features(
            signal,
            rpm=rpm,
            sample_rate_hz=sample_rate_hz,
            channel=channel,
            return_rms=True,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    frame_probs = clf.predict_proba(scaler.transform(features))
    avg = aggregate_frame_probs(
        frame_probs, ["rec"] * frame_probs.shape[0], classes, rms
    )
    probs = avg.loc["rec"].values
    scores = {c: float(probs[i]) for i, c in enumerate(classes)}
    decision = apply_abstain(
        scores, threshold=abstain_threshold, min_margin=min_margin
    )
    true_label = str(row["class_label"]) if row is not None else None
    pred = decision["predicted_label"]
    return {
        "file": str(file_path),
        "channel": ch_key,
        "rpm": rpm,
        "model_name": model_name,
        "protocol": protocol,
        "round": rid,
        "true_label": true_label,
        "predicted_label": pred,
        "abstained": decision["abstained"],
        "abstain_reason": decision.get("reason"),
        "confidence": decision["confidence"],
        "margin": decision["margin"],
        "scores": scores,
        "correct": (pred == true_label) if true_label and pred != "abstain" else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict bearing condition from a CWRU .mat recording."
    )
    parser.add_argument("mat_file", type=Path)
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE_HZ)
    parser.add_argument(
        "--model",
        choices=["yamnet", "physics", "stats", "baseline"],
        default="yamnet",
    )
    parser.add_argument(
        "--protocol",
        choices=["leave_one_load", "leave_one_severity"],
        default="leave_one_load",
    )
    parser.add_argument("--channel", choices=["DE", "FE"], default="DE")
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--load-hp", type=int, choices=[0, 1, 2, 3], default=None)
    parser.add_argument(
        "--abstain-threshold",
        type=float,
        default=DEFAULT_ABSTAIN_THRESHOLD,
        help="If max class probability is below this, predict abstain",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=DEFAULT_MIN_MARGIN,
        help="Also abstain if (top1-top2) probability margin is below this",
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args(argv)

    try:
        result = predict_file(
            args.mat_file,
            sample_rate_hz=args.sample_rate,
            model_name="stats" if args.model == "baseline" else args.model,
            protocol=args.protocol,
            channel=args.channel,
            round_id=args.round,
            load_hp=args.load_hp,
            abstain_threshold=args.abstain_threshold,
            min_margin=args.min_margin,
            models_dir=args.models_dir,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"file: {result['file']}")
    print(f"channel: {result['channel']}")
    print(f"rpm: {result['rpm']:.1f}")
    print(f"model: {result['model_name']} ({result['protocol']} round {result['round']})")
    print(f"predicted: {result['predicted_label']}")
    print(f"confidence: {result['confidence']:.4f}  abstained={result['abstained']}")
    print("scores:")
    for label in LABELS:
        print(f"  {label}: {result['scores'].get(label, 0.0):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
