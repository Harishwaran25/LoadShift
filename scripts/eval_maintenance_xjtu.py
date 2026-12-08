#!/usr/bin/env python3
"""Leave-one-bearing maintenance eval on XJTU-SY episodes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.maintenance_env import CostModel  # noqa: E402
from src.paths import MODELS_DIR, REPORTS_DIR  # noqa: E402
from src.rl_policy import evaluate_leave_one_run_rl  # noqa: E402
from src.threshold_policy import evaluate_leave_one_run  # noqa: E402
from src.xjtu_episodes import load_all_episodes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--no-rms-floor", action="store_true")
    parser.add_argument("--no-warm-start", action="store_true")
    args = parser.parse_args()

    try:
        episodes = load_all_episodes()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    # XJTU 1-min snapshots (strided): shorter horizon than IMS.
    # lead_hours=2 keeps "timely" meaningful on short accelerated lives.
    stop_interval = 6.0
    cost = CostModel(lead_hours=2.0)
    print(f"XJTU bearings: {len(episodes)}")
    baseline = evaluate_leave_one_run(
        episodes, cost=cost, stop_interval_hours=stop_interval
    )
    rl = evaluate_leave_one_run_rl(
        episodes,
        cost=cost,
        stop_interval_hours=stop_interval,
        train_episodes=args.episodes,
        models_dir=MODELS_DIR / "maintenance_rl_xjtu",
        warm_start=not args.no_warm_start,
        use_rms_floor=not args.no_rms_floor,
        variant_name="xjtu_rl",
    )
    out = {
        "dataset": "XJTU-SY",
        "n_bearings": len(episodes),
        "stop_interval_hours": stop_interval,
        "baseline": {
            "catch_rate": baseline.get("catch_rate"),
            "premature_rate": baseline.get("premature_rate"),
            "miss_rate": baseline.get("miss_rate"),
            "mean_cost": baseline.get("mean_cost"),
            "folds": baseline.get("folds"),
        },
        "rl": {
            "catch_rate": rl.get("catch_rate"),
            "premature_rate": rl.get("premature_rate"),
            "miss_rate": rl.get("miss_rate"),
            "mean_cost": rl.get("mean_cost"),
            "warm_start": rl.get("warm_start"),
            "use_rms_floor": rl.get("use_rms_floor"),
            "folds": rl.get("folds"),
        },
        "delta": {
            "catch_rate": float(rl["catch_rate"]) - float(baseline["catch_rate"]),
            "premature_rate": float(rl["premature_rate"]) - float(baseline["premature_rate"]),
            "mean_cost": float(rl["mean_cost"]) - float(baseline["mean_cost"]),
        },
        "note": (
            "External RTF beyond IMS: 15 XJTU-SY bearings, leave-one-bearing, "
            "lead_hours=2 (fair for short accelerated lives), stop_interval=6h, "
            "RL without RMS floor. Does not claim plant generality."
        ),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "maintenance_xjtu.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_bearings", "baseline", "rl", "delta", "note") if k != "baseline"}, indent=2))
    print(
        "baseline",
        {k: baseline[k] for k in ("catch_rate", "premature_rate", "miss_rate", "mean_cost")},
    )
    print("rl", {k: rl[k] for k in ("catch_rate", "premature_rate", "miss_rate", "mean_cost")})
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
