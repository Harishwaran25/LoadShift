#!/usr/bin/env python3
"""Run IMS threshold + RL ablation matrix; write maintenance_ablations.json."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import REPORTS_DIR  # noqa: E402

VARIANTS = [
    {
        "name": "rl_default",
        "args": [],
        "out": REPORTS_DIR / "maintenance_rl.json",
    },
    {
        "name": "rl_no_floor",
        "args": ["--no-rms-floor", "--variant", "rl_no_floor"],
        "out": REPORTS_DIR / "maintenance_rl_no_floor.json",
    },
    {
        "name": "rl_no_warmstart",
        "args": ["--no-warm-start", "--variant", "rl_no_warmstart"],
        "out": REPORTS_DIR / "maintenance_rl_no_warmstart.json",
    },
    {
        "name": "rl_no_floor_no_warmstart",
        "args": [
            "--no-rms-floor",
            "--no-warm-start",
            "--variant",
            "rl_no_floor_no_warmstart",
        ],
        "out": REPORTS_DIR / "maintenance_rl_no_floor_no_warmstart.json",
    },
]


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def _metrics(path: Path) -> dict:
    data = json.loads(path.read_text())
    return {
        "catch_rate": data.get("catch_rate"),
        "premature_rate": data.get("premature_rate"),
        "miss_rate": data.get("miss_rate"),
        "mean_cost": data.get("mean_cost"),
        "warm_start": data.get("warm_start"),
        "use_rms_floor": data.get("use_rms_floor"),
        "n_healthy_train": data.get("n_healthy_train"),
        "folds": data.get("folds"),
    }


def _is_win(rl: dict, baseline: dict) -> dict:
    b_catch = float(baseline.get("catch_rate") or 0)
    r_catch = float(rl.get("catch_rate") or 0)
    b_prem = float(baseline.get("premature_rate") or 0)
    r_prem = float(rl.get("premature_rate") or 0)
    b_cost = float(baseline.get("mean_cost") or 0)
    r_cost = float(rl.get("mean_cost") or 0)
    no_worse_prem = r_prem <= b_prem + 1e-12
    catch_win = r_catch > b_catch + 1e-12 and no_worse_prem
    cost_win = r_cost < b_cost - 1e-9 and no_worse_prem
    tie = (
        abs(r_catch - b_catch) < 1e-12
        and abs(r_prem - b_prem) < 1e-12
        and abs(r_cost - b_cost) < 1e-6
    )
    return {
        "catch_win": catch_win,
        "cost_win": cost_win,
        "win": bool(catch_win or cost_win),
        "tie": tie,
        "delta_catch": r_catch - b_catch,
        "delta_premature": r_prem - b_prem,
        "delta_cost": r_cost - b_cost,
    }


def main() -> int:
    py = sys.executable
    episodes = 100
    if "--episodes" in sys.argv:
        i = sys.argv.index("--episodes")
        episodes = int(sys.argv[i + 1])

    baseline_path = REPORTS_DIR / "maintenance_baseline.json"
    if not baseline_path.exists():
        _run([py, "scripts/eval_maintenance_baseline.py"])

    for v in VARIANTS:
        cmd = [
            py,
            "scripts/train_maintenance_rl.py",
            "--episodes",
            str(episodes),
            "--out-json",
            str(v["out"]),
            *v["args"],
        ]
        _run(cmd)

    baseline = json.loads(baseline_path.read_text())
    variants = {}
    wins = []
    for v in VARIANTS:
        m = _metrics(v["out"])
        cmp = _is_win(m, baseline)
        variants[v["name"]] = {**m, "vs_threshold": cmp}
        if cmp["win"]:
            wins.append(v["name"])

    # Prefer a no-floor winner if present.
    preferred = None
    for name in (
        "rl_no_floor",
        "rl_no_floor_no_warmstart",
        "rl_default",
        "rl_no_warmstart",
    ):
        if name in wins:
            preferred = name
            break

    note_parts = []
    if preferred:
        note_parts.append(
            f"Best honest win vs threshold on IMS LOO: {preferred} "
            f"(catch/cost improved without higher premature)."
        )
    else:
        note_parts.append(
            "No RL ablation beat the RMS threshold on IMS LOO under the win rule "
            "(better catch or lower cost without higher premature). Results reported honestly."
        )
    note_parts.append(
        "Ablations remove warm-start and/or RMS floor; training mixes healthy IMS negatives."
    )

    out = {
        "baseline": {
            "catch_rate": baseline.get("catch_rate"),
            "premature_rate": baseline.get("premature_rate"),
            "miss_rate": baseline.get("miss_rate"),
            "mean_cost": baseline.get("mean_cost"),
        },
        "variants": variants,
        "winning_variants": wins,
        "preferred_variant": preferred,
        "note": " ".join(note_parts),
    }
    dest = REPORTS_DIR / "maintenance_ablations.json"
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("winning_variants", "preferred_variant", "note")}, indent=2))
    print(f"Wrote {dest}")

    # Refresh legacy comparison against default RL.
    _run([py, "scripts/eval_maintenance_rl.py"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
