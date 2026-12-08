"""Bootstrap CIs, McNemar test, and size×load breakdowns."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def bootstrap_accuracy_ci(
    correct: Iterable[bool],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    arr = np.asarray(list(correct), dtype=bool)
    n = arr.size
    if n == 0:
        return {"accuracy": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    point = float(arr.mean())
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        samples.append(float(arr[idx].mean()))
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return {
        "accuracy": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "n": int(n),
        "n_boot": n_boot,
    }


def mcnemar_test(y_true: Iterable[str], pred_a: Iterable[str], pred_b: Iterable[str]) -> dict:
    """McNemar mid-p style exact test on paired correctness (b vs c discordant)."""
    yt = list(y_true)
    a = list(pred_a)
    b = list(pred_b)
    both_correct = 0
    both_wrong = 0
    a_only = 0
    b_only = 0
    for t, pa, pb in zip(yt, a, b):
        ca, cb = pa == t, pb == t
        if ca and cb:
            both_correct += 1
        elif (not ca) and (not cb):
            both_wrong += 1
        elif ca and (not cb):
            a_only += 1
        else:
            b_only += 1
    # Exact binomial test on discordant pairs under H0 p=0.5
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(a_only, n=discordant, p=0.5).pvalue)
    return {
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "p_value": p_value,
        "significant_0_05": bool(p_value < 0.05),
    }


def by_size_load_table(pred_df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    meta = metadata.set_index("recording_id")
    rows = []
    for model_name, g in pred_df.groupby("model_name"):
        for rid, row in g.set_index("recording_id").iterrows():
            size = float(meta.loc[rid, "fault_size_in"]) if "fault_size_in" in meta.columns else math.nan
            rows.append(
                {
                    "model_name": model_name,
                    "recording_id": rid,
                    "load_hp": int(row["load_hp"]),
                    "fault_size_in": size,
                    "true_label": row["true_label"],
                    "pred_label": row["pred_label"],
                    "correct": bool(row["correct"]),
                }
            )
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail
    summary = (
        detail.groupby(["model_name", "fault_size_in", "load_hp"], dropna=False)
        .agg(correct=("correct", "sum"), total=("correct", "size"))
        .reset_index()
    )
    summary["accuracy"] = summary["correct"] / summary["total"]
    return summary
