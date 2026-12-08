"""Industry-oriented cost / operating-point metrics."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.abstain import DEFAULT_MIN_MARGIN, selective_metrics
from src.paths import LABELS


def class_error_breakdown(pred_df: pd.DataFrame) -> dict:
    """Per-class recall and healthy→fault false-alarm counts."""
    out = {}
    for model_name, g in pred_df.groupby("model_name"):
        by_true = {}
        for label in LABELS:
            sub = g[g["true_label"] == label]
            n = len(sub)
            by_true[label] = {
                "n": n,
                "recall": float((sub["pred_label"] == label).mean()) if n else None,
                "misses": int((sub["pred_label"] != label).sum()) if n else 0,
            }
        healthy = g[g["true_label"] == "healthy"]
        fa = int((healthy["pred_label"] != "healthy").sum()) if len(healthy) else 0
        faults = g[g["true_label"] != "healthy"]
        miss_as_healthy = (
            int((faults["pred_label"] == "healthy").sum()) if len(faults) else 0
        )
        out[model_name] = {
            "by_true_label": by_true,
            "healthy_false_alarms": fa,
            "healthy_false_alarm_rate": fa / len(healthy) if len(healthy) else None,
            "fault_missed_as_healthy": miss_as_healthy,
            "fault_missed_as_healthy_rate": (
                miss_as_healthy / len(faults) if len(faults) else None
            ),
        }
    return out


def abstain_operating_curve(
    pred_df: pd.DataFrame,
    thresholds: list[float] | None = None,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> pd.DataFrame:
    """Sweep confidence thresholds → coverage / selective accuracy / FA."""
    thresholds = thresholds or [0.40, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90]
    rows = []
    for model_name, g in pred_df.groupby("model_name"):
        scores_list = [
            {c: float(row[f"prob_{c}"]) for c in LABELS} for _, row in g.iterrows()
        ]
        trues = [str(x) for x in g["true_label"].tolist()]
        for thr in thresholds:
            m = selective_metrics(
                trues, scores_list, threshold=thr, min_margin=min_margin
            )
            rows.append({"model_name": model_name, **m})
    return pd.DataFrame(rows)


def scores_from_prediction_row(row: Mapping) -> dict[str, float]:
    return {c: float(row[f"prob_{c}"]) for c in LABELS}
