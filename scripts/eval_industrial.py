#!/usr/bin/env python3
"""
Industry-facing evaluation on existing leave-one-load DE predictions:

- per-class recall / healthy false alarms / fault→healthy misses
- abstain operating curve (coverage vs selective accuracy)
- writes reports/industrial_metrics.json + CSVs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.abstain import DEFAULT_ABSTAIN_THRESHOLD, DEFAULT_MIN_MARGIN  # noqa: E402
from src.cost_metrics import abstain_operating_curve, class_error_breakdown  # noqa: E402
from src.paths import REPORTS_DIR  # noqa: E402


def main() -> int:
    pred_path = REPORTS_DIR / "predictions.csv"
    if not pred_path.exists():
        print("Missing reports/predictions.csv — run the pipeline first", file=sys.stderr)
        return 1
    pred_df = pd.read_csv(pred_path)
    needed = [c for c in pred_df.columns if c.startswith("prob_")]
    if len(needed) < 4:
        print("predictions.csv lacks per-class probabilities", file=sys.stderr)
        return 1

    costs = class_error_breakdown(pred_df)
    curve = abstain_operating_curve(
        pred_df, min_margin=DEFAULT_MIN_MARGIN
    )
    default_ops = (
        curve[
            (curve["threshold"] == DEFAULT_ABSTAIN_THRESHOLD)
        ]
        .set_index("model_name")
        .to_dict(orient="index")
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    curve.to_csv(REPORTS_DIR / "abstain_operating_curve.csv", index=False)
    payload = {
        "note": (
            "Forced-decision metrics come from predictions.csv. "
            "Abstain curve uses confidence threshold + min margin "
            f"{DEFAULT_MIN_MARGIN}."
        ),
        "forced_decision_costs": costs,
        "default_abstain_ops": default_ops,
        "defaults": {
            "abstain_threshold": DEFAULT_ABSTAIN_THRESHOLD,
            "min_margin": DEFAULT_MIN_MARGIN,
        },
    }
    (REPORTS_DIR / "industrial_metrics.json").write_text(json.dumps(payload, indent=2))

    print("Forced-decision cost view")
    for model, stats in costs.items():
        print(
            f"  {model}: healthy_FA={stats['healthy_false_alarms']} "
            f"({stats['healthy_false_alarm_rate']})  "
            f"fault→healthy={stats['fault_missed_as_healthy']} "
            f"({stats['fault_missed_as_healthy_rate']})"
        )
    print("\nAbstain operating curve (excerpt @ default threshold)")
    print(
        curve[curve["threshold"] == DEFAULT_ABSTAIN_THRESHOLD][
            [
                "model_name",
                "coverage",
                "selective_accuracy",
                "healthy_false_alarm_rate",
                "fault_missed_as_healthy_rate",
            ]
        ].to_string(index=False)
    )
    print(f"\nWrote {REPORTS_DIR / 'industrial_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
