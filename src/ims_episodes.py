"""Build ordered run-to-failure episode tables for IMS failed bearings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.health_indicators import HI_COLUMNS, add_trend_features, snapshot_health_indicators
from src.io_ims import (
    channel_index,
    find_set_dir,
    list_snapshot_files,
    load_snapshot,
    parse_ims_timestamp,
)
from src.paths import DATA_IMS, IMS_EPISODES_DIR, IMS_MANIFEST_CSV, IMS_RPM

# Failed bearings used as maintenance episodes (IMS readme).
FAILED_EPISODES = [
    {
        "episode_id": "set1_bearing3",
        "set_id": 1,
        "bearing": 3,
        "fault_label": "inner_race",
        "is_failure_run": True,
        "description": "Set 1 Bearing 3 — inner race defect at end of test",
    },
    {
        "episode_id": "set1_bearing4",
        "set_id": 1,
        "bearing": 4,
        "fault_label": "ball_fault",
        "is_failure_run": True,
        "description": "Set 1 Bearing 4 — roller element defect at end of test",
    },
    {
        "episode_id": "set2_bearing1",
        "set_id": 2,
        "bearing": 1,
        "fault_label": "outer_race",
        "is_failure_run": True,
        "description": "Set 2 Bearing 1 — outer race failure at end of test",
    },
    {
        "episode_id": "set3_bearing3",
        "set_id": 3,
        "bearing": 3,
        "fault_label": "outer_race",
        "is_failure_run": True,
        "description": "Set 3 Bearing 3 — outer race failure at end of test",
    },
]

# Co-running bearings that did not fail — used as false-replace negatives in training.
HEALTHY_EPISODES = [
    {
        "episode_id": "set1_bearing1_healthy",
        "set_id": 1,
        "bearing": 1,
        "fault_label": "healthy",
        "is_failure_run": False,
        "description": "Set 1 Bearing 1 — co-running healthy negative",
    },
    {
        "episode_id": "set1_bearing2_healthy",
        "set_id": 1,
        "bearing": 2,
        "fault_label": "healthy",
        "is_failure_run": False,
        "description": "Set 1 Bearing 2 — co-running healthy negative",
    },
    {
        "episode_id": "set2_bearing2_healthy",
        "set_id": 2,
        "bearing": 2,
        "fault_label": "healthy",
        "is_failure_run": False,
        "description": "Set 2 Bearing 2 — co-running healthy negative",
    },
    {
        "episode_id": "set2_bearing3_healthy",
        "set_id": 2,
        "bearing": 3,
        "fault_label": "healthy",
        "is_failure_run": False,
        "description": "Set 2 Bearing 3 — co-running healthy negative",
    },
    {
        "episode_id": "set3_bearing1_healthy",
        "set_id": 3,
        "bearing": 1,
        "fault_label": "healthy",
        "is_failure_run": False,
        "description": "Set 3 Bearing 1 — co-running healthy negative",
    },
]


def build_manifest(ims_root: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    """Scan IMS set directories and write manifest.csv."""
    root = ims_root or DATA_IMS
    rows = []
    for set_id in (1, 2, 3):
        set_dir = find_set_dir(root, set_id)
        files = list_snapshot_files(set_dir)
        for i, path in enumerate(files):
            ts = parse_ims_timestamp(path.name)
            rows.append(
                {
                    "set_id": set_id,
                    "file_index": i,
                    "file_name": path.name,
                    "rel_path": str(path.relative_to(root)),
                    "timestamp": ts.isoformat(sep=" ") if ts else "",
                    "n_channels": {1: 8, 2: 4, 3: 4}[set_id],
                }
            )
    df = pd.DataFrame(rows)
    dest = out_path or IMS_MANIFEST_CSV
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return df


def build_episode(
    episode: dict,
    ims_root: Path | None = None,
    stride: int = 1,
    max_snapshots: int | None = None,
) -> pd.DataFrame:
    """
    Compute HI table for one failed bearing.

    Failure index = last snapshot (IMS stopped near debris / impending failure).
    ``stride`` keeps every Nth file for faster experiments.
    """
    root = ims_root or DATA_IMS
    set_id = int(episode["set_id"])
    bearing = int(episode["bearing"])
    set_dir = find_set_dir(root, set_id)
    files = list_snapshot_files(set_dir)
    if stride > 1:
        files = files[::stride]
    if max_snapshots is not None:
        files = files[:max_snapshots]

    ch = channel_index(set_id, bearing)
    rows = []
    t0 = None
    for i, path in enumerate(files):
        signal, sr = load_snapshot(path, set_id=set_id, channel_idx=ch)
        hi = snapshot_health_indicators(signal, sample_rate_hz=sr, rpm=IMS_RPM, channel="IMS")
        ts = parse_ims_timestamp(path.name)
        if t0 is None and ts is not None:
            t0 = ts
        hours = (ts - t0).total_seconds() / 3600.0 if (ts and t0) else float(i) * (10.0 / 60.0) * stride
        rows.append(
            {
                "episode_id": episode["episode_id"],
                "set_id": set_id,
                "bearing": bearing,
                "fault_label": episode["fault_label"],
                "step": i,
                "file_name": path.name,
                "timestamp": ts.isoformat(sep=" ") if ts else "",
                "hours_from_start": hours,
                **hi,
            }
        )

    rows = add_trend_features(rows)
    df = pd.DataFrame(rows)
    # EOL = last index (IMS convention for failed runs; end of record for healthy).
    df["failure_step"] = len(df) - 1
    end_h = float(df["hours_from_start"].iloc[-1])
    df["hours_to_failure"] = end_h - df["hours_from_start"]
    is_fail = bool(episode.get("is_failure_run", True))
    df["is_failure_run"] = is_fail
    df["is_failure"] = (df["step"] == df["failure_step"]) & is_fail
    return df


def build_all_episodes(
    ims_root: Path | None = None,
    out_dir: Path | None = None,
    stride: int = 1,
    episodes: list[dict] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build and cache episode CSVs under data/ims/episodes/."""
    dest = out_dir or IMS_EPISODES_DIR
    dest.mkdir(parents=True, exist_ok=True)
    eps = episodes or (FAILED_EPISODES + HEALTHY_EPISODES)
    out: dict[str, pd.DataFrame] = {}
    for ep in eps:
        print(f"Building episode {ep['episode_id']}...")
        df = build_episode(ep, ims_root=ims_root, stride=stride)
        path = dest / f"{ep['episode_id']}.csv"
        df.to_csv(path, index=False)
        out[ep["episode_id"]] = df
        print(
            f"  -> {path.name} steps={len(df)} fault={ep['fault_label']} "
            f"failure_run={ep.get('is_failure_run', True)}"
        )
    summary = pd.DataFrame(
        [
            {
                "episode_id": ep["episode_id"],
                "set_id": ep["set_id"],
                "bearing": ep["bearing"],
                "fault_label": ep["fault_label"],
                "is_failure_run": bool(ep.get("is_failure_run", True)),
                "n_steps": len(out[ep["episode_id"]]),
                "duration_hours": float(out[ep["episode_id"]]["hours_from_start"].iloc[-1]),
                "path": str(dest / f"{ep['episode_id']}.csv"),
            }
            for ep in eps
        ]
    )
    summary.to_csv(dest / "index.csv", index=False)
    return out


def load_episode(episode_id: str, episodes_dir: Path | None = None) -> pd.DataFrame:
    path = (episodes_dir or IMS_EPISODES_DIR) / f"{episode_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing episode table: {path}. Build with download_ims.py")
    return pd.read_csv(path)


def load_all_episodes(episodes_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    return {ep["episode_id"]: load_episode(ep["episode_id"], episodes_dir) for ep in FAILED_EPISODES}


def load_healthy_episodes(episodes_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    out = {}
    for ep in HEALTHY_EPISODES:
        path = (episodes_dir or IMS_EPISODES_DIR) / f"{ep['episode_id']}.csv"
        if path.exists():
            out[ep["episode_id"]] = pd.read_csv(path)
    return out


def observation_matrix(
    df: pd.DataFrame,
    include_classifier: bool = False,
) -> np.ndarray:
    """Stack HI (+ optional classifier) columns into a float matrix."""
    cols = list(HI_COLUMNS)
    if include_classifier:
        for c in ("yamnet_fault_mass", "physics_target_energy", "yamnet_confidence"):
            if c in df.columns:
                cols.append(c)
    return df[cols].to_numpy(dtype=np.float32)
