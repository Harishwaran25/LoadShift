"""Simple vibration-threshold maintenance policy (Phase-2 baseline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.maintenance_env import ACTION_MONITOR, ACTION_REPLACE, CostModel, MaintenanceEnv, run_policy


def fit_rms_thresholds(
    train_dfs: list[pd.DataFrame],
    high_mult: float = 4.0,
    low_mult: float = 2.5,
    early_frac: float = 0.2,
) -> dict[str, float]:
    """
    Fit high/low RMS thresholds from early portions of training runs.

    Uses median early RMS × multipliers (more stable than extreme quantiles
    on short early windows).
    High: replace immediately when exceeded.
    Low: replace only if a planned stop is imminent.
    """
    early_rms = []
    for df in train_dfs:
        n = max(10, int(len(df) * early_frac))
        # Cap early window so long set-3 runs don't include degradation.
        n = min(n, 80)
        early_rms.append(df["rms"].iloc[:n].to_numpy(dtype=np.float64))
    all_early = np.concatenate(early_rms)
    med = float(np.median(all_early))
    return {
        "rms_high": med * high_mult,
        "rms_low": med * low_mult,
        "imminent_hours": 24.0,
        "early_median_rms": med,
    }


def make_threshold_policy(thresholds: dict[str, float]):
    """Policy using raw (unnormalized) RMS from the env's current step."""

    rms_high = float(thresholds["rms_high"])
    rms_low = float(thresholds["rms_low"])
    imminent = float(thresholds.get("imminent_hours", 12.0))

    def policy(_obs: np.ndarray, env: MaintenanceEnv) -> int:
        step = env.step_idx
        rms = float(env.df["rms"].iloc[step])
        h_stop = env._hours_to_planned_stop(step)
        if rms >= rms_high:
            return ACTION_REPLACE
        if rms >= rms_low and h_stop <= imminent:
            return ACTION_REPLACE
        return ACTION_MONITOR

    return policy


def evaluate_leave_one_run(
    episodes: dict[str, pd.DataFrame],
    cost: CostModel | None = None,
    stop_interval_hours: float = 72.0,
) -> dict:
    """Leave-one-run-out threshold baseline evaluation."""
    cost = cost or CostModel()
    ids = list(episodes.keys())
    folds = []
    for holdout in ids:
        train = [episodes[i] for i in ids if i != holdout]
        thr = fit_rms_thresholds(train)
        policy = make_threshold_policy(thr)
        env = MaintenanceEnv(
            episodes[holdout],
            cost=cost,
            stop_interval_hours=stop_interval_hours,
        )
        result = run_policy(env, policy)
        folds.append(
            {
                "holdout": holdout,
                "thresholds": thr,
                "caught": result.caught,
                "premature": result.premature,
                "missed": result.missed,
                "replace_step": result.replace_step,
                "lead_time_hours": result.lead_time_hours,
                "total_cost": result.total_cost,
                "n_steps": result.n_steps,
            }
        )

    n = len(folds)
    summary = {
        "policy": "rms_threshold",
        "n_folds": n,
        "catch_rate": sum(f["caught"] for f in folds) / n,
        "premature_rate": sum(f["premature"] for f in folds) / n,
        "miss_rate": sum(f["missed"] for f in folds) / n,
        "mean_cost": float(np.mean([f["total_cost"] for f in folds])),
        "mean_lead_time_hours": float(
            np.mean([f["lead_time_hours"] for f in folds if f["lead_time_hours"] is not None])
            if any(f["lead_time_hours"] is not None for f in folds)
            else np.nan
        ),
        "folds": folds,
        "cost_model": {
            "premature_replace": cost.premature_replace,
            "missed_failure": cost.missed_failure,
            "timely_replace": cost.timely_replace,
            "monitor_step": cost.monitor_step,
            "lead_hours": cost.lead_hours,
        },
        "stop_interval_hours": stop_interval_hours,
    }
    return summary
