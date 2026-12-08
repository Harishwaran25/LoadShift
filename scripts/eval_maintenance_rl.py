#!/usr/bin/env python3
"""Compare RL vs threshold baseline; write maintenance_comparison.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import REPORTS_DIR  # noqa: E402


def main() -> int:
    base_path = REPORTS_DIR / "maintenance_baseline.json"
    rl_path = REPORTS_DIR / "maintenance_rl.json"
    if not base_path.exists():
        print(f"Missing {base_path}; run eval_maintenance_baseline.py", file=sys.stderr)
        return 1
    if not rl_path.exists():
        print(f"Missing {rl_path}; run train_maintenance_rl.py", file=sys.stderr)
        return 1

    baseline = json.loads(base_path.read_text())
    rl = json.loads(rl_path.read_text())

    def premature_count(summary: dict) -> int:
        return sum(1 for f in summary.get("folds", []) if f.get("premature"))

    b_pre = premature_count(baseline)
    r_pre = premature_count(rl)
    fewer = None
    if b_pre > 0:
        fewer = (b_pre - r_pre) / b_pre
    elif r_pre == 0:
        fewer = 0.0

    b_catch = float(baseline.get("catch_rate") or 0.0)
    r_catch = float(rl.get("catch_rate") or 0.0)
    b_prem = float(baseline.get("premature_rate") if baseline.get("premature_rate") is not None else 1.0)
    r_prem = float(rl.get("premature_rate") if rl.get("premature_rate") is not None else 1.0)
    b_cost = float(baseline.get("mean_cost") or 0.0)
    r_cost = float(rl.get("mean_cost") or 0.0)

    comparison = {
        "baseline": {
            "catch_rate": baseline.get("catch_rate"),
            "premature_rate": baseline.get("premature_rate"),
            "miss_rate": baseline.get("miss_rate"),
            "mean_cost": baseline.get("mean_cost"),
            "premature_count": b_pre,
        },
        "rl": {
            "catch_rate": rl.get("catch_rate"),
            "premature_rate": rl.get("premature_rate"),
            "miss_rate": rl.get("miss_rate"),
            "mean_cost": rl.get("mean_cost"),
            "premature_count": r_pre,
            "include_classifier_features": rl.get("include_classifier_features"),
        },
        "delta": {
            "catch_rate": r_catch - b_catch,
            "premature_rate": r_prem - b_prem,
            "mean_cost": r_cost - b_cost,
            "fewer_premature_fraction_vs_baseline": fewer,
        },
        "claim_ready": bool(r_catch >= b_catch and r_prem <= b_prem),
        "note": (
            "Default RL (warm-start + RMS floor) vs threshold on IMS leave-one-out. "
            "See maintenance_ablations.json for no-floor / no-warm-start variants "
            "and maintenance_xjtu.json for external XJTU-SY RTF. "
            "Does not claim plant generality."
        ),
    }
    out = REPORTS_DIR / "maintenance_comparison.json"
    out.write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
