"""Train and evaluate YAMNet vs stats vs physics under multiple protocols."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.features_baseline import frame_baseline_features
from src.features_physics import frame_physics_features
from src.features_yamnet import load_cached_embeddings
from src.io_mat import load_channel, load_rpm
from src.cost_metrics import abstain_operating_curve, class_error_breakdown
from src.metrics_extra import bootstrap_accuracy_ci, by_size_load_table, mcnemar_test
from src.paths import DATA_RAW, LABELS, METADATA_CSV, MODELS_DIR, REPORTS_DIR
from src.preprocess import frame_rms
from src.splits import (
    leave_one_load_rounds,
    leave_one_severity_rounds,
    split_by_load,
    split_by_severity,
)
from src.voting import aggregate_frame_probs


def _stack_features(rows: pd.DataFrame, feature_fn):
    Xs, ys, weights, rec_ids, rms_all = [], [], [], [], []
    for _, row in rows.iterrows():
        rid = str(row["recording_id"])
        feats, rms = feature_fn(row)
        n = feats.shape[0]
        Xs.append(feats)
        ys.extend([str(row["class_label"])] * n)
        weights.extend([1.0 / n] * n)
        rec_ids.extend([rid] * n)
        rms_all.append(rms)
    return (
        np.vstack(Xs).astype(np.float32),
        np.asarray(ys),
        np.asarray(weights, dtype=np.float32),
        rec_ids,
        np.concatenate(rms_all).astype(np.float32),
    )


def make_feature_fns(channel: str = "DE"):
    channel = channel.upper()

    def yamnet_feature_fn(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        feats = load_cached_embeddings(str(row["recording_id"]), channel=channel)
        signal, _ = load_channel(DATA_RAW / str(row["file_name"]), channel=channel)
        rms = frame_rms(signal, sample_rate_hz=int(row["sample_rate_hz"]))
        if rms.shape[0] != feats.shape[0]:
            # Cache / framing mismatch: fall back to uniform quality weights.
            rms = np.ones(feats.shape[0], dtype=np.float32)
        return feats, rms

    def stats_feature_fn(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        signal, _ = load_channel(DATA_RAW / str(row["file_name"]), channel=channel)
        return frame_baseline_features(
            signal, sample_rate_hz=int(row["sample_rate_hz"]), return_rms=True
        )

    def physics_feature_fn(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        path = DATA_RAW / str(row["file_name"])
        signal, _ = load_channel(path, channel=channel)
        rpm = load_rpm(path, load_hp=int(row["load_hp"]))
        return frame_physics_features(
            signal,
            rpm=rpm,
            sample_rate_hz=int(row["sample_rate_hz"]),
            channel=channel,
            return_rms=True,
        )

    return {
        "yamnet": yamnet_feature_fn,
        "stats": stats_feature_fn,
        "physics": physics_feature_fn,
    }


def train_one_round(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_fn,
    model_name: str,
    round_id: int,
    models_dir: Path,
    protocol: str,
    channel: str = "DE",
    extra_fields: dict | None = None,
) -> dict:
    X_train, y_train, w_train, _, _ = _stack_features(train_df, feature_fn)
    X_test, _, _, test_rec_ids, test_rms = _stack_features(test_df, feature_fn)

    encoder = LabelEncoder()
    encoder.fit(LABELS)
    y_train_enc = encoder.transform(y_train)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=4000, solver="lbfgs")
    clf.fit(X_train_s, y_train_enc, sample_weight=w_train)

    classes = list(encoder.classes_)
    frame_probs = clf.predict_proba(X_test_s)
    avg = aggregate_frame_probs(frame_probs, test_rec_ids, classes, test_rms)
    pred = avg.idxmax(axis=1)
    truth = (
        test_df.set_index("recording_id")["class_label"].reindex(avg.index).astype(str)
    )

    out_dir = models_dir / protocol / channel / model_name / f"round_{round_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "classifier": clf,
            "label_encoder": encoder,
            "labels": LABELS,
            "model_name": model_name,
            "round": round_id,
            "protocol": protocol,
            "channel": channel,
        },
        out_dir / "bundle.joblib",
    )
    avg.to_csv(out_dir / "recording_probs.csv")

    y_true = truth.values
    y_pred = pred.values
    details = []
    for rid, true_y, pred_y in zip(avg.index, y_true, y_pred):
        row = test_df.loc[test_df["recording_id"] == rid].iloc[0]
        details.append(
            {
                "recording_id": rid,
                "load_hp": int(row["load_hp"]),
                "fault_size_in": float(row.get("fault_size_in", np.nan)),
                "true_label": true_y,
                "pred_label": pred_y,
                "correct": bool(true_y == pred_y),
                "confidence": float(avg.loc[rid].max()),
                **{f"prob_{c}": float(avg.loc[rid, c]) for c in LABELS},
            }
        )

    result = {
        "model_name": model_name,
        "protocol": protocol,
        "channel": channel,
        "round": round_id,
        "n_correct": int((y_true == y_pred).sum()),
        "n_total": len(y_true),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "labels": LABELS,
        "predictions": details,
    }
    if extra_fields:
        result.update(extra_fields)
    return result


def _summarize_protocol(all_results: list[dict], metadata: pd.DataFrame) -> dict:
    by_model: dict[str, list] = {}
    for r in all_results:
        by_model.setdefault(r["model_name"], []).append(r)

    summary = {
        "protocol": all_results[0]["protocol"] if all_results else None,
        "channel": all_results[0]["channel"] if all_results else None,
        "models": {},
        "comparison": {},
        "mcnemar": {},
    }

    pred_rows = []
    for model_name, rounds in by_model.items():
        preds = [p for r in rounds for p in r["predictions"]]
        y_true = [p["true_label"] for p in preds]
        y_pred = [p["pred_label"] for p in preds]
        correct_flags = [p["correct"] for p in preds]
        ci = bootstrap_accuracy_ci(correct_flags)
        by_load = {}
        for load in sorted({p["load_hp"] for p in preds}):
            subset = [p for p in preds if p["load_hp"] == load]
            by_load[str(load)] = {
                "correct": sum(p["correct"] for p in subset),
                "total": len(subset),
                "accuracy": sum(p["correct"] for p in subset) / len(subset),
            }
        summary["models"][model_name] = {
            "correct": sum(correct_flags),
            "total": len(preds),
            "accuracy": float(np.mean(correct_flags)) if preds else None,
            "macro_f1": float(
                f1_score(
                    y_true, y_pred, labels=LABELS, average="macro", zero_division=0
                )
            )
            if preds
            else None,
            "bootstrap_ci": ci,
            "confusion_matrix": confusion_matrix(
                y_true, y_pred, labels=LABELS
            ).tolist(),
            "labels": LABELS,
            "by_load": by_load,
        }
        for p in preds:
            pred_rows.append({"model_name": model_name, **p})

    pred_df = pd.DataFrame(pred_rows)
    if not pred_df.empty and "fault_size_in" in metadata.columns:
        size_load = by_size_load_table(pred_df, metadata)
        summary["by_size_load"] = size_load.to_dict(orient="records")

    # Pairwise McNemar vs yamnet
    if "yamnet" in by_model:
        y_preds = {
            p["recording_id"]: p
            for r in by_model["yamnet"]
            for p in r["predictions"]
        }
        for other in by_model:
            if other == "yamnet":
                continue
            o_preds = {
                p["recording_id"]: p
                for r in by_model[other]
                for p in r["predictions"]
            }
            common = sorted(set(y_preds) & set(o_preds))
            summary["mcnemar"][f"yamnet_vs_{other}"] = mcnemar_test(
                [y_preds[i]["true_label"] for i in common],
                [y_preds[i]["pred_label"] for i in common],
                [o_preds[i]["pred_label"] for i in common],
            )

    if "yamnet" in summary["models"] and "physics" in summary["models"]:
        y = summary["models"]["yamnet"]
        p = summary["models"]["physics"]
        summary["comparison"] = {
            "primary": "yamnet_vs_physics",
            "yamnet_minus_physics_correct": y["correct"] - p["correct"],
            "yamnet_accuracy": y["accuracy"],
            "physics_accuracy": p["accuracy"],
            "stats_accuracy": summary["models"].get("stats", {}).get("accuracy"),
            "winner": (
                "yamnet"
                if y["correct"] > p["correct"]
                else "physics"
                if p["correct"] > y["correct"]
                else "tie"
            ),
        }

    if not pred_df.empty and all(f"prob_{c}" in pred_df.columns for c in LABELS):
        summary["cost_metrics"] = class_error_breakdown(pred_df)
        curve = abstain_operating_curve(pred_df)
        summary["abstain_operating_curve"] = curve.to_dict(orient="records")
    return summary, pred_df


def _write_disagreements(pred_df: pd.DataFrame, path: Path, left="yamnet", right="physics"):
    if pred_df.empty:
        pd.DataFrame().to_csv(path, index=False)
        return
    a = pred_df[pred_df["model_name"] == left].set_index("recording_id")
    b = pred_df[pred_df["model_name"] == right].set_index("recording_id")
    rows = []
    for rid in a.index.intersection(b.index):
        if a.loc[rid, "pred_label"] == b.loc[rid, "pred_label"]:
            continue
        rows.append(
            {
                "recording_id": rid,
                "load_hp": int(a.loc[rid, "load_hp"]),
                "fault_size_in": float(a.loc[rid, "fault_size_in"]),
                "true_label": a.loc[rid, "true_label"],
                f"{left}_pred": a.loc[rid, "pred_label"],
                f"{right}_pred": b.loc[rid, "pred_label"],
                f"{left}_correct": bool(a.loc[rid, "correct"]),
                f"{right}_correct": bool(b.loc[rid, "correct"]),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def run_protocol(
    metadata: pd.DataFrame,
    protocol: str,
    channel: str,
    models_dir: Path,
    reports_dir: Path,
) -> dict:
    feature_fns = make_feature_fns(channel=channel)
    all_results = []

    if protocol == "leave_one_load":
        for info in leave_one_load_rounds():
            train_df, test_df = split_by_load(metadata, info["held_out_load_hp"])
            for model_name, feature_fn in feature_fns.items():
                result = train_one_round(
                    train_df,
                    test_df,
                    feature_fn,
                    model_name=model_name,
                    round_id=info["round"],
                    models_dir=models_dir,
                    protocol=protocol,
                    channel=channel,
                    extra_fields={"held_out_load_hp": info["held_out_load_hp"]},
                )
                all_results.append(result)
    elif protocol == "leave_one_severity":
        for info in leave_one_severity_rounds(metadata):
            train_df, test_df = split_by_severity(
                metadata, info["held_out_fault_size_in"]
            )
            for model_name, feature_fn in feature_fns.items():
                result = train_one_round(
                    train_df,
                    test_df,
                    feature_fn,
                    model_name=model_name,
                    round_id=info["round"],
                    models_dir=models_dir,
                    protocol=protocol,
                    channel=channel,
                    extra_fields={
                        "held_out_fault_size_in": info["held_out_fault_size_in"]
                    },
                )
                all_results.append(result)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    summary, pred_df = _summarize_protocol(all_results, metadata)
    tag = f"{protocol}_{channel.lower()}"
    (reports_dir / f"metrics_{tag}.json").write_text(json.dumps(summary, indent=2))
    pred_df.to_csv(reports_dir / f"predictions_{tag}.csv", index=False)
    if "by_size_load" in summary:
        pd.DataFrame(summary["by_size_load"]).to_csv(
            reports_dir / f"by_size_load_{tag}.csv", index=False
        )
    for model_name, stats in summary["models"].items():
        cm = pd.DataFrame(
            stats["confusion_matrix"], index=stats["labels"], columns=stats["labels"]
        )
        cm.to_csv(reports_dir / f"confusion_{tag}_{model_name}.csv")
    _write_disagreements(
        pred_df, reports_dir / f"disagreements_{tag}.csv", left="yamnet", right="physics"
    )
    # Also keep legacy names for the primary DE leave-one-load run
    if protocol == "leave_one_load" and channel.upper() == "DE":
        (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
        pred_df.to_csv(reports_dir / "predictions.csv", index=False)
        _write_disagreements(pred_df, reports_dir / "disagreements.csv")
        if "by_size_load" in summary:
            pd.DataFrame(summary["by_size_load"]).to_csv(
                reports_dir / "by_size_load.csv", index=False
            )
    return summary


def run_all(
    metadata_path: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    protocols: list[str] | None = None,
) -> dict:
    metadata = pd.read_csv(metadata_path or METADATA_CSV)
    models_dir = models_dir or MODELS_DIR
    reports_dir = reports_dir or REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    protocols = protocols or [
        "leave_one_load:DE",
        "leave_one_severity:DE",
        "leave_one_load:FE",
    ]
    all_summaries = {}
    for item in protocols:
        protocol, channel = item.split(":")
        print(f"Running protocol={protocol} channel={channel} ...")
        all_summaries[item] = run_protocol(
            metadata, protocol=protocol, channel=channel, models_dir=models_dir, reports_dir=reports_dir
        )
    (reports_dir / "metrics_all_protocols.json").write_text(
        json.dumps(all_summaries, indent=2)
    )
    return all_summaries
