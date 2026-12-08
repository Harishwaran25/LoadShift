#!/usr/bin/env python3
"""
Check whether CWRU-trained YAMNet / physics heads track IMS degradation.

Gate rule: Spearman corr(fault_mass or target_energy, -hours_to_failure) >= 0.3
on at least half of failed bearings → allow classifier features in RL state.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features_physics import frame_physics_features  # noqa: E402
from src.features_yamnet import extract_embeddings  # noqa: E402
from src.ims_episodes import FAILED_EPISODES, load_all_episodes  # noqa: E402
from src.io_ims import find_set_dir, list_snapshot_files, load_snapshot  # noqa: E402
from src.paths import (  # noqa: E402
    DATA_IMS,
    IMS_EPISODES_DIR,
    IMS_RPM,
    IMS_SAMPLE_RATE_HZ,
    LABELS,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.preprocess import prepare_yamnet_waveform  # noqa: E402
from src.voting import aggregate_frame_probs  # noqa: E402

GATE_MIN_CORR = 0.30
GATE_MIN_FRACTION = 0.5


def _load_bundle(model_name: str, round_id: int = 1):
    path = (
        MODELS_DIR
        / "leave_one_load"
        / "DE"
        / model_name
        / f"round_{round_id}"
        / "bundle.joblib"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing CWRU model bundle: {path}")
    return joblib.load(path)


def _fault_mass(scores: dict[str, float]) -> float:
    return float(sum(v for k, v in scores.items() if k != "healthy"))


def _physics_target_energy(feats: np.ndarray, fault_label: str) -> float:
    """Mean relevant band energy from physics feature rows (see features_physics)."""
    # indices: bpfo=1, bpfi=3, bsf2=6
    if fault_label == "outer_race":
        idx = 1
    elif fault_label == "inner_race":
        idx = 3
    else:
        idx = 6
    return float(np.mean(feats[:, idx]))


def score_snapshot(
    signal: np.ndarray,
    sr: int,
    fault_label: str,
    yamnet_bundle,
    physics_bundle,
) -> dict:
    # YAMNet
    y_scaler, y_clf, y_enc = (
        yamnet_bundle["scaler"],
        yamnet_bundle["classifier"],
        yamnet_bundle["label_encoder"],
    )
    y_classes = list(y_enc.classes_)
    waveform = prepare_yamnet_waveform(signal, sample_rate_hz=sr)
    # Pad to at least one YAMNet frame (~0.96 s at 16 kHz)
    min_len = int(0.96 * 16_000)
    if waveform.size < min_len:
        waveform = np.pad(waveform, (0, min_len - waveform.size))
    emb = extract_embeddings(waveform)
    y_probs = y_clf.predict_proba(y_scaler.transform(emb))
    y_avg = aggregate_frame_probs(
        y_probs, ["r"] * len(y_probs), y_classes, np.ones(len(y_probs))
    ).loc["r"]
    y_scores = {c: float(y_avg[c]) for c in y_classes}

    # Physics with IMS geometry
    p_scaler, p_clf, p_enc = (
        physics_bundle["scaler"],
        physics_bundle["classifier"],
        physics_bundle["label_encoder"],
    )
    p_classes = list(p_enc.classes_)
    p_feats, p_rms = frame_physics_features(
        signal,
        rpm=IMS_RPM,
        sample_rate_hz=sr,
        channel="IMS",
        return_rms=True,
    )
    p_probs = p_clf.predict_proba(p_scaler.transform(p_feats))
    p_avg = aggregate_frame_probs(
        p_probs, ["r"] * len(p_probs), p_classes, p_rms
    ).loc["r"]
    p_scores = {c: float(p_avg[c]) for c in p_classes}

    return {
        "yamnet_fault_mass": _fault_mass(y_scores),
        "yamnet_confidence": float(max(y_scores.values())),
        "yamnet_pred": max(y_scores, key=y_scores.get),
        "physics_fault_mass": _fault_mass(p_scores),
        "physics_target_energy": _physics_target_energy(p_feats, fault_label),
        "physics_confidence": float(max(p_scores.values())),
        "physics_pred": max(p_scores, key=p_scores.get),
    }


def eval_episode_transfer(
    episode_id: str,
    ep_df: pd.DataFrame,
    yamnet_bundle,
    physics_bundle,
    max_points: int = 40,
) -> dict:
    meta = next(e for e in FAILED_EPISODES if e["episode_id"] == episode_id)
    set_id = int(meta["set_id"])
    bearing = int(meta["bearing"])
    set_dir = find_set_dir(DATA_IMS, set_id)
    files = {p.name: p for p in list_snapshot_files(set_dir)}

    # Subsample episode rows evenly for transfer scoring.
    n = len(ep_df)
    idxs = np.linspace(0, n - 1, num=min(max_points, n), dtype=int)
    rows = []
    for i in idxs:
        row = ep_df.iloc[int(i)]
        path = files.get(str(row["file_name"]))
        if path is None:
            continue
        signal, sr = load_snapshot(path, set_id=set_id, bearing=bearing)
        scores = score_snapshot(
            signal, sr, str(row["fault_label"]), yamnet_bundle, physics_bundle
        )
        rows.append(
            {
                "step": int(row["step"]),
                "hours_to_failure": float(row["hours_to_failure"]),
                "rms": float(row["rms"]),
                **scores,
            }
        )
    sdf = pd.DataFrame(rows)
    if sdf.empty:
        return {"episode_id": episode_id, "error": "no_scored_rows"}

    # Correlation vs degradation progress (smaller hours_to_failure → later).
    progress = -sdf["hours_to_failure"].to_numpy()
    def corr(col: str) -> float:
        if sdf[col].std() < 1e-12:
            return 0.0
        r, _ = spearmanr(sdf[col], progress)
        return float(r) if np.isfinite(r) else 0.0

    return {
        "episode_id": episode_id,
        "fault_label": meta["fault_label"],
        "n_scored": len(sdf),
        "corr_yamnet_fault_mass": corr("yamnet_fault_mass"),
        "corr_physics_fault_mass": corr("physics_fault_mass"),
        "corr_physics_target_energy": corr("physics_target_energy"),
        "corr_rms": corr("rms"),
        "series": sdf.to_dict(orient="records"),
    }


def apply_gate(per_episode: list[dict]) -> dict:
    yam_ok = [
        e["corr_yamnet_fault_mass"] >= GATE_MIN_CORR
        for e in per_episode
        if "corr_yamnet_fault_mass" in e
    ]
    phys_ok = [
        max(e.get("corr_physics_fault_mass", 0), e.get("corr_physics_target_energy", 0))
        >= GATE_MIN_CORR
        for e in per_episode
        if "corr_physics_fault_mass" in e
    ]
    yam_frac = float(np.mean(yam_ok)) if yam_ok else 0.0
    phys_frac = float(np.mean(phys_ok)) if phys_ok else 0.0
    use_yamnet = yam_frac >= GATE_MIN_FRACTION
    use_physics = phys_frac >= GATE_MIN_FRACTION
    return {
        "gate_min_corr": GATE_MIN_CORR,
        "gate_min_fraction": GATE_MIN_FRACTION,
        "yamnet_pass_fraction": yam_frac,
        "physics_pass_fraction": phys_frac,
        "use_yamnet_in_rl_state": use_yamnet,
        "use_physics_in_rl_state": use_physics,
        "use_classifier_features": bool(use_yamnet or use_physics),
        "note": (
            "Classifier probs/energies added to RL state only if gate passes; "
            "HI-only state remains the default when transfer is weak."
        ),
    }


def annotate_episodes_with_transfer(
    per_episode: list[dict],
    gate: dict,
) -> None:
    """Write optional classifier columns into cached episode CSVs (interpolated)."""
    if not gate.get("use_classifier_features"):
        return
    for e in per_episode:
        if "series" not in e:
            continue
        path = IMS_EPISODES_DIR / f"{e['episode_id']}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        series = pd.DataFrame(e["series"])
        # Map scored steps onto full episode via nearest step.
        step_to = {
            int(r.step): r
            for r in series.itertuples(index=False)
        }
        scored_steps = np.asarray(sorted(step_to.keys()))

        def nearest(step: int):
            j = int(scored_steps[np.argmin(np.abs(scored_steps - step))])
            return step_to[j]

        df["yamnet_fault_mass"] = [float(nearest(int(s)).yamnet_fault_mass) for s in df["step"]]
        df["yamnet_confidence"] = [float(nearest(int(s)).yamnet_confidence) for s in df["step"]]
        df["physics_target_energy"] = [
            float(nearest(int(s)).physics_target_energy) for s in df["step"]
        ]
        df.to_csv(path, index=False)


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        episodes = load_all_episodes()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("Loading CWRU leave-one-load DE round_1 bundles...")
    yamnet_bundle = _load_bundle("yamnet", 1)
    physics_bundle = _load_bundle("physics", 1)

    per = []
    for ep_id, df in episodes.items():
        print(f"Transfer scoring {ep_id} ({len(df)} steps)...")
        try:
            result = eval_episode_transfer(ep_id, df, yamnet_bundle, physics_bundle)
        except Exception as exc:  # noqa: BLE001
            print(f"  error: {exc}")
            result = {"episode_id": ep_id, "error": str(exc)}
        per.append(result)
        if "corr_yamnet_fault_mass" in result:
            print(
                f"  yamnet_corr={result['corr_yamnet_fault_mass']:.3f} "
                f"physics_energy_corr={result['corr_physics_target_energy']:.3f} "
                f"rms_corr={result['corr_rms']:.3f}"
            )

    gate = apply_gate([e for e in per if "error" not in e])
    annotate_episodes_with_transfer(per, gate)

    # Drop heavy series from summary file copy; keep in detailed CSV.
    summary_eps = []
    for e in per:
        slim = {k: v for k, v in e.items() if k != "series"}
        summary_eps.append(slim)
        if "series" in e:
            pd.DataFrame(e["series"]).to_csv(
                REPORTS_DIR / f"ims_transfer_{e['episode_id']}.csv", index=False
            )

    out = {
        "labels": LABELS,
        "sample_rate_hz_ims": IMS_SAMPLE_RATE_HZ,
        "episodes": summary_eps,
        "gate": gate,
    }
    path = REPORTS_DIR / "ims_transfer.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {path}")
    print("Gate:", json.dumps(gate, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
