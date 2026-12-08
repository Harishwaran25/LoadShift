#!/usr/bin/env python3
"""Leave-one-run-out RMS threshold maintenance baseline on IMS episodes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ims_episodes import load_all_episodes  # noqa: E402
from src.paths import REPORTS_DIR  # noqa: E402
from src.threshold_policy import evaluate_leave_one_run  # noqa: E402


def main() -> int:
    try:
        episodes = load_all_episodes()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Evaluating threshold baseline on {len(episodes)} episodes...")
    summary = evaluate_leave_one_run(episodes)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "maintenance_baseline.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "folds"}, indent=2))
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
