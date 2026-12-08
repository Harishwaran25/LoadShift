#!/usr/bin/env python3
"""Train TensorFlow DQN maintenance policies (leave-one-run-out folds)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ims_episodes import load_all_episodes, load_healthy_episodes  # noqa: E402
from src.paths import MODELS_DIR, REPORTS_DIR  # noqa: E402
from src.rl_policy import evaluate_leave_one_run_rl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--use-classifier",
        action="store_true",
        help="Include transfer-gated classifier features if present in episode CSVs",
    )
    parser.add_argument(
        "--auto-classifier",
        action="store_true",
        help="Read reports/ims_transfer.json gate and enable classifier features if allowed",
    )
    parser.add_argument("--no-warm-start", action="store_true")
    parser.add_argument("--no-rms-floor", action="store_true")
    parser.add_argument(
        "--no-healthy",
        action="store_true",
        help="Do not mix IMS healthy negatives into training",
    )
    parser.add_argument(
        "--variant",
        default="",
        help="Variant name for reports/models (auto from flags if empty)",
    )
    parser.add_argument(
        "--out-json",
        default="",
        help="Optional report path (default reports/maintenance_rl.json or variant)",
    )
    args = parser.parse_args()

    try:
        episodes = load_all_episodes()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    healthy = {} if args.no_healthy else load_healthy_episodes()
    include = args.use_classifier
    if args.auto_classifier:
        gate_path = REPORTS_DIR / "ims_transfer.json"
        if gate_path.exists():
            gate = json.loads(gate_path.read_text()).get("gate", {})
            include = bool(gate.get("use_classifier_features", False))
            print(f"Transfer gate → use_classifier_features={include}")
        else:
            print("No ims_transfer.json; using HI-only state")

    warm_start = not args.no_warm_start
    use_rms_floor = not args.no_rms_floor
    if args.variant:
        variant = args.variant
    elif warm_start and use_rms_floor:
        variant = "rl_default"
    elif (not warm_start) and (not use_rms_floor):
        variant = "rl_no_floor_no_warmstart"
    elif not use_rms_floor:
        variant = "rl_no_floor"
    else:
        variant = "rl_no_warmstart"

    out_dir = MODELS_DIR / "maintenance_rl" / variant
    print(
        f"Training DQN leave-one-run ({args.episodes} eps/fold) variant={variant} "
        f"warm_start={warm_start} rms_floor={use_rms_floor} healthy={len(healthy)}"
    )
    summary = evaluate_leave_one_run_rl(
        episodes,
        include_classifier=include,
        train_episodes=args.episodes,
        models_dir=out_dir,
        warm_start=warm_start,
        use_rms_floor=use_rms_floor,
        healthy_episodes=healthy or None,
        variant_name=variant,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(args.out_json) if args.out_json else REPORTS_DIR / f"maintenance_{variant}.json"
    if variant == "rl_default" and not args.out_json:
        # Keep legacy path as the default RL artifact.
        path = REPORTS_DIR / "maintenance_rl.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("variant", "catch_rate", "premature_rate", "miss_rate", "mean_cost")}, indent=2))
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
