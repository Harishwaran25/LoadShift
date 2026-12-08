"""Unit tests for IMS loader helpers and maintenance reward accounting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bearing_geometry import characteristic_hz
from src.health_indicators import snapshot_health_indicators
from src.io_ims import parse_ims_timestamp
from src.maintenance_env import (
    ACTION_MONITOR,
    ACTION_REPLACE,
    CostModel,
    MaintenanceEnv,
)
from src.preprocess import resample_to_rate


def test_parse_ims_timestamp():
    ts = parse_ims_timestamp("2003.10.22.12.06.24")
    assert ts is not None
    assert ts.year == 2003 and ts.month == 10 and ts.day == 22


def test_za2115_freqs_positive():
    chars = characteristic_hz(2000.0, channel="IMS")
    assert chars["bpfo"] > 0
    assert chars["bpfi"] > chars["bpfo"]
    assert chars["bearing"] == "Rexnord ZA-2115"


def test_resample_20k_to_16k():
    x = np.random.randn(20_000).astype(np.float32)
    y = resample_to_rate(x, 20_000, 16_000)
    assert abs(y.size - 16_000) <= 2


def test_snapshot_health_indicators():
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 1, 20_480).astype(np.float32)
    hi = snapshot_health_indicators(sig, sample_rate_hz=20_000, rpm=2000.0)
    assert hi["rms"] > 0
    assert "bpfo_energy" in hi


def _toy_episode(n: int = 40, fail_ramp_from: int = 30) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rms = 0.1 + (0.5 if i >= fail_ramp_from else 0.0) + 0.001 * i
        rows.append(
            {
                "episode_id": "toy",
                "set_id": 2,
                "bearing": 1,
                "fault_label": "outer_race",
                "step": i,
                "file_name": f"f{i}",
                "timestamp": "",
                "hours_from_start": float(i),
                "rms": rms,
                "kurtosis": 3.0,
                "crest_factor": 3.0,
                "peak": rms * 3,
                "envelope_rms": rms,
                "bpfo_energy": 0.01,
                "bpfi_energy": 0.01,
                "bsf2_energy": 0.01,
                "delta_rms": 0.0,
                "rms_slope": 0.0,
                "kurtosis_slope": 0.0,
                "failure_step": n - 1,
                "hours_to_failure": float(n - 1 - i),
                "is_failure": i == n - 1,
            }
        )
    return pd.DataFrame(rows)


def test_missed_failure_cost():
    env = MaintenanceEnv(
        _toy_episode(), cost=CostModel(lead_hours=5.0, missed_failure=50.0), stop_interval_hours=20.0
    )
    done = False
    while not done:
        _, _, done, _ = env.step(ACTION_MONITOR)
    res = env.result()
    assert res.missed
    assert res.total_cost >= 50.0


def test_timely_replace_reward():
    cost = CostModel(lead_hours=10.0, premature_replace=10.0, timely_bonus=12.0)
    env = MaintenanceEnv(_toy_episode(), cost=cost, stop_interval_hours=50.0)
    env.reset()
    # Advance to within lead window (hours_to_failure <= 10 → step >= 29 for n=40)
    for _ in range(32):
        env.step(ACTION_MONITOR)
    _, _, done, info = env.step(ACTION_REPLACE)
    assert done
    assert info["outcome"] == "timely"
    res = env.result()
    assert res.caught
    assert not res.premature


def test_premature_replace_cost():
    cost = CostModel(lead_hours=5.0, premature_replace=10.0)
    env = MaintenanceEnv(_toy_episode(), cost=cost, stop_interval_hours=50.0)
    env.reset()
    _, _, done, info = env.step(ACTION_REPLACE)
    assert done and info["outcome"] == "premature"
    assert env.result().premature


def test_healthy_negative_survive_and_false_replace():
    df = _toy_episode()
    df["fault_label"] = "healthy"
    df["is_failure_run"] = False
    env = MaintenanceEnv(df, cost=CostModel(false_replace=12.0, survive_bonus=4.0))
    done = False
    while not done:
        _, _, done, info = env.step(ACTION_MONITOR)
    assert info["outcome"] == "survived"
    assert env.result().survived

    env2 = MaintenanceEnv(df, cost=CostModel(false_replace=12.0))
    _, _, done, info = env2.step(ACTION_REPLACE)
    assert done and info["outcome"] == "false_replace"
    assert env2.result().false_replace
    assert env2.result().premature
