#!/usr/bin/env python3
"""Visual demo with YAMNet vs physics vs stats, abstain, and protocol metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.abstain import (  # noqa: E402
    DEFAULT_ABSTAIN_THRESHOLD,
    DEFAULT_MIN_MARGIN,
    apply_abstain,
)
from src.features_baseline import frame_baseline_features  # noqa: E402
from src.features_physics import frame_physics_features  # noqa: E402
from src.features_yamnet import load_cached_embeddings  # noqa: E402
from src.io_mat import load_channel, load_rpm  # noqa: E402
from src.paths import (  # noqa: E402
    DATA_RAW,
    LABELS,
    METADATA_CSV,
    MODELS_DIR,
    REPORTS_DIR,
    SAMPLE_RATE_HZ,
)
from src.preprocess import frame_rms  # noqa: E402
from src.voting import aggregate_frame_probs  # noqa: E402

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)

_META = None
_METRICS = None
_BUNDLES: dict = {}


def meta() -> pd.DataFrame:
    global _META
    if _META is None:
        _META = pd.read_csv(METADATA_CSV)
    return _META


def metrics_primary() -> dict:
    global _METRICS
    if _METRICS is None:
        path = REPORTS_DIR / "metrics.json"
        _METRICS = json.loads(path.read_text()) if path.exists() else {"models": {}}
    return _METRICS


def load_json(name: str) -> dict:
    path = REPORTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


def disagreements() -> list[dict]:
    path = REPORTS_DIR / "disagreements.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return [] if df.empty else df.to_dict(orient="records")


def snr_levels() -> list[dict]:
    path = REPORTS_DIR / "snr_robustness.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get("levels", [])


def bundle(model_name: str, round_id: int, protocol="leave_one_load", channel="DE"):
    key = (protocol, channel, model_name, round_id)
    if key not in _BUNDLES:
        path = (
            MODELS_DIR
            / protocol
            / channel
            / model_name
            / f"round_{round_id}"
            / "bundle.joblib"
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing model: {path}")
        _BUNDLES[key] = joblib.load(path)
    return _BUNDLES[key]


def row_for(recording_id: str) -> pd.Series:
    hit = meta()[meta()["recording_id"] == recording_id]
    if hit.empty:
        raise KeyError(recording_id)
    return hit.iloc[0]


def predict_recording(
    recording_id: str,
    model_name: str = "yamnet",
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict:
    row = row_for(recording_id)
    load_hp = int(row["load_hp"])
    round_id = load_hp + 1
    b = bundle(model_name, round_id)
    scaler, clf, encoder = b["scaler"], b["classifier"], b["label_encoder"]
    classes = list(encoder.classes_)
    path = DATA_RAW / str(row["file_name"])

    signal, _ = load_channel(path, channel="DE")
    sr = int(row["sample_rate_hz"])
    if model_name == "yamnet":
        features = load_cached_embeddings(recording_id, channel="DE")
        rms = frame_rms(signal, sample_rate_hz=sr)
        if rms.shape[0] != features.shape[0]:
            rms = np.ones(features.shape[0], dtype=np.float32)
    elif model_name == "physics":
        rpm = load_rpm(path, load_hp=load_hp)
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
    probs = avg.loc["rec"].values
    scores = {c: float(probs[i]) for i, c in enumerate(classes)}
    decision = apply_abstain(
        scores, threshold=abstain_threshold, min_margin=min_margin
    )
    pred = decision["predicted_label"]
    true_label = str(row["class_label"])
    return {
        "recording_id": recording_id,
        "true_label": true_label,
        "load_hp": load_hp,
        "fault_size_in": float(row["fault_size_in"]) if "fault_size_in" in row else None,
        "round": round_id,
        "train_loads": [x for x in [0, 1, 2, 3] if x != load_hp],
        "model_name": model_name,
        "predicted_label": pred,
        "abstained": decision["abstained"],
        "abstain_reason": decision.get("reason"),
        "confidence": decision["confidence"],
        "margin": decision["margin"],
        "correct": (pred == true_label) if pred != "abstain" else False,
        "scores": scores,
    }


def waveform_payload(recording_id: str, window_s: float = 0.12, max_points: int = 1800):
    row = row_for(recording_id)
    signal, channel = load_channel(DATA_RAW / str(row["file_name"]), channel="DE")
    sr = int(row["sample_rate_hz"])
    n = min(signal.size, int(window_s * sr))
    step = max(1, n // max_points)
    seg = signal[:n:step]
    t = (np.arange(seg.size) * step) / sr
    return {
        "recording_id": recording_id,
        "label": str(row["class_label"]),
        "load_hp": int(row["load_hp"]),
        "fault_size_in": float(row["fault_size_in"]) if "fault_size_in" in row else 0.0,
        "channel": channel,
        "t": t.astype(float).tolist(),
        "y": seg.astype(float).tolist(),
        "ymin": float(seg.min()),
        "ymax": float(seg.max()),
    }


@app.get("/")
def home():
    return render_template("home.html", page="home")


@app.get("/signals")
def signals():
    return render_template("signals.html", page="signals")


@app.get("/lab")
def lab():
    return render_template("lab.html", page="lab")


@app.get("/results")
def results():
    return render_template("results.html", page="results")


@app.get("/robustness")
def robustness():
    return render_template("robustness.html", page="robustness")


@app.get("/cases")
def cases():
    return render_template("cases.html", page="cases")


@app.get("/maintenance")
def maintenance():
    return render_template("maintenance.html", page="maintenance")


@app.get("/chat")
def chat():
    return render_template("chat.html", page="chat")


@app.get("/api/chat")
def api_chat_boot():
    from demo.chat_agent import load_faq, match_answer

    faq = load_faq()
    return jsonify(
        {
            "welcome": faq.get("welcome"),
            "reply": faq.get("welcome"),
            "suggestions": faq.get("suggestions", []),
        }
    )


@app.post("/api/chat")
def api_chat():
    from demo.chat_agent import match_answer

    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", ""))[:500]
    result = match_answer(message)
    return jsonify(result)


@app.get("/api/overview")
def api_overview():
    m = meta()
    recordings = [
        {
            "recording_id": str(r.recording_id),
            "class_label": str(r.class_label),
            "load_hp": int(r.load_hp),
            "fault_size_in": float(getattr(r, "fault_size_in", 0.0)),
            "file_name": str(r.file_name),
        }
        for r in m.itertuples(index=False)
    ]
    primary = metrics_primary()
    return jsonify(
        {
            "labels": LABELS,
            "label_titles": {
                "healthy": "Healthy bearing",
                "inner_race": "Inner-race fault",
                "outer_race": "Outer-race fault",
                "ball_fault": "Ball fault",
                "abstain": "Abstain",
            },
            "recordings": recordings,
            "n_recordings": len(recordings),
            "metrics": primary.get("models", {}),
            "comparison": primary.get("comparison", {}),
            "mcnemar": primary.get("mcnemar", {}),
            "protocols": {
                "leave_one_load_DE": primary,
                "leave_one_severity_DE": load_json("metrics_leave_one_severity_de.json"),
                "leave_one_load_FE": load_json("metrics_leave_one_load_fe.json"),
            },
            "disagreements": disagreements(),
            "snr_levels": snr_levels(),
            "industrial": load_json("industrial_metrics.json"),
            "streaming": load_json("streaming_latency.json"),
            "abstain_threshold_default": DEFAULT_ABSTAIN_THRESHOLD,
            "min_margin_default": DEFAULT_MIN_MARGIN,
            "sample_rate_hz": SAMPLE_RATE_HZ,
        }
    )


@app.get("/api/waveforms")
def api_waveforms():
    load_hp = int(request.args.get("load_hp", 0))
    m = meta()
    subset = m[m["load_hp"] == load_hp]
    if "fault_size_in" in subset.columns:
        preferred = subset[subset["fault_size_in"].isin([0.0, 0.007])]
        if not preferred.empty:
            subset = preferred
    traces = []
    for label in LABELS:
        hit = subset[subset["class_label"] == label]
        if hit.empty:
            continue
        traces.append(waveform_payload(str(hit.iloc[0]["recording_id"])))
    ymin = min(p["ymin"] for p in traces)
    ymax = max(p["ymax"] for p in traces)
    for p in traces:
        p["shared_ymin"] = ymin
        p["shared_ymax"] = ymax
    return jsonify({"load_hp": load_hp, "traces": traces})


@app.get("/api/compare")
def api_compare():
    recording_id = request.args.get("recording_id", "IR007_0")
    threshold = float(request.args.get("abstain_threshold", DEFAULT_ABSTAIN_THRESHOLD))
    min_margin = float(request.args.get("min_margin", DEFAULT_MIN_MARGIN))
    try:
        yamnet = predict_recording(recording_id, "yamnet", threshold, min_margin)
        physics = predict_recording(recording_id, "physics", threshold, min_margin)
        stats = predict_recording(recording_id, "stats", threshold, min_margin)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 400
    return jsonify(
        {
            "recording_id": recording_id,
            "true_label": yamnet["true_label"],
            "load_hp": yamnet["load_hp"],
            "fault_size_in": yamnet["fault_size_in"],
            "train_loads": yamnet["train_loads"],
            "abstain_threshold": threshold,
            "min_margin": min_margin,
            "yamnet": yamnet,
            "physics": physics,
            "stats": stats,
        }
    )


@app.get("/api/maintenance")
def api_maintenance():
    from src.ims_episodes import FAILED_EPISODES, HEALTHY_EPISODES

    return jsonify(
        {
            "episodes": FAILED_EPISODES,
            "healthy_negatives": HEALTHY_EPISODES,
            "transfer": load_json("ims_transfer.json"),
            "baseline": load_json("maintenance_baseline.json"),
            "rl": load_json("maintenance_rl.json"),
            "comparison": load_json("maintenance_comparison.json"),
            "ablations": load_json("maintenance_ablations.json"),
            "xjtu": load_json("maintenance_xjtu.json"),
        }
    )


@app.get("/api/maintenance/episode")
def api_maintenance_episode():
    from src.ims_episodes import load_episode
    from src.maintenance_env import CostModel, MaintenanceEnv, run_policy
    from src.rl_policy import DQNAgent, make_greedy_policy
    from src.threshold_policy import fit_rms_thresholds, make_threshold_policy

    episode_id = request.args.get("id", "set2_bearing1")
    try:
        df = load_episode(episode_id)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404

    baseline = load_json("maintenance_baseline.json")
    rl_rep = load_json("maintenance_rl.json")
    thr_fold = next((f for f in baseline.get("folds", []) if f.get("holdout") == episode_id), {})
    rl_fold = next((f for f in rl_rep.get("folds", []) if f.get("holdout") == episode_id), {})

    hours = df["hours_from_start"].astype(float).tolist()
    rms = df["rms"].astype(float).tolist()
    duration = float(hours[-1]) if hours else 0.0
    stop_interval = float(baseline.get("stop_interval_hours", 72.0))
    planned = [t for t in np.arange(stop_interval, duration + 1e-9, stop_interval)]

    # Live threshold replace hour for this episode (fit on other runs if available).
    from src.ims_episodes import FAILED_EPISODES, load_all_episodes

    try:
        all_eps = load_all_episodes()
        train = [all_eps[e["episode_id"]] for e in FAILED_EPISODES if e["episode_id"] != episode_id]
        thr = fit_rms_thresholds(train) if train else fit_rms_thresholds([df])
        env = MaintenanceEnv(df, cost=CostModel(), stop_interval_hours=stop_interval)
        thr_res = run_policy(env, make_threshold_policy(thr))
        thr_hour = (
            float(df["hours_from_start"].iloc[thr_res.replace_step])
            if thr_res.replace_step is not None
            else None
        )
    except Exception:  # noqa: BLE001
        thr_res = None
        thr_hour = None
        thr = {}

    rl_hour = None
    rl_res = None
    q_gap = []
    model_dir = MODELS_DIR / "maintenance_rl" / "rl_default" / f"holdout_{episode_id}"
    if not model_dir.exists():
        model_dir = MODELS_DIR / "maintenance_rl" / f"holdout_{episode_id}"
    if model_dir.exists():
        try:
            agent = DQNAgent.load(model_dir)
            env = MaintenanceEnv(df, cost=CostModel(), stop_interval_hours=stop_interval)
            rms_floor = float(thr.get("rms_low", 0.0))
            rl_res = run_policy(env, make_greedy_policy(agent, rms_floor=rms_floor))
            if rl_res.replace_step is not None:
                rl_hour = float(df["hours_from_start"].iloc[rl_res.replace_step])
            # Preference curve: Q(replace) - Q(monitor), subsampled for the chart.
            stride = max(1, len(df) // 180)
            env_q = MaintenanceEnv(df, cost=CostModel(), stop_interval_hours=stop_interval)
            obs = env_q.reset()
            for i in range(len(df)):
                if i % stride == 0 or i == len(df) - 1:
                    q = agent.q(np.asarray(obs, dtype=np.float32)[None, :], training=False)
                    q = np.asarray(q).reshape(-1)
                    q_gap.append(
                        {
                            "hour": float(df["hours_from_start"].iloc[i]),
                            "gap": float(q[1] - q[0]),
                        }
                    )
                if i >= len(df) - 1:
                    break
                # Advance with monitor to walk the full timeline for Q viz.
                obs, _, done, _ = env_q.step(0)
                if done:
                    break
        except Exception:  # noqa: BLE001
            rl_res = None
            q_gap = []

    def result_payload(fold, live):
        if live is not None:
            return {
                "caught": live.caught,
                "premature": live.premature,
                "missed": live.missed,
                "lead_time_hours": live.lead_time_hours,
                "total_cost": live.total_cost,
                "replace_step": live.replace_step,
                "n_replace_actions": int(sum(1 for a in live.actions if a == 1)),
            }
        return fold

    def decision_callout(live):
        if live is None or live.replace_step is None:
            return None
        step = int(live.replace_step)
        row = df.iloc[step]
        h = float(row["hours_from_start"])
        k = int(np.floor(h / stop_interval))
        next_stop = (k + 1) * stop_interval
        if abs(h - k * stop_interval) < 1e-9 and k > 0:
            h_stop = 0.0
        else:
            h_stop = max(0.0, next_stop - h)
        early_med = float(thr.get("early_median_rms") or 0.0) or None
        rms_val = float(row["rms"])
        return {
            "step": step,
            "hour": h,
            "rms": rms_val,
            "rms_over_early_median": (rms_val / early_med) if early_med else None,
            "hours_to_planned_stop": h_stop,
            "hours_to_failure": float(row["hours_to_failure"]),
            "outcome": (
                "caught" if live.caught else "missed" if live.missed else "premature"
            ),
        }

    return jsonify(
        {
            "episode_id": episode_id,
            "fault_label": str(df["fault_label"].iloc[0]),
            "n_steps": len(df),
            "duration_hours": duration,
            "hours": hours,
            "rms": rms,
            "planned_stops": planned,
            "threshold_replace_hour": thr_hour,
            "rl_replace_hour": rl_hour,
            "threshold_actions": list(thr_res.actions) if thr_res else [],
            "rl_actions": list(rl_res.actions) if rl_res else [],
            "threshold_decision": decision_callout(thr_res),
            "rl_decision": decision_callout(rl_res),
            "q_gap": q_gap,
            "threshold": result_payload(thr_fold, thr_res),
            "rl": result_payload(rl_fold, rl_res),
            "thresholds": thr,
        }
    )


def main() -> None:
    global _META, _METRICS, _BUNDLES
    _META = None
    _METRICS = None
    _BUNDLES = {}
    print("Bearing demo → http://127.0.0.1:5050")
    app.run(host="127.0.0.1", port=5050, debug=False)


if __name__ == "__main__":
    main()
