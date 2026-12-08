"""Build HI episode tables for XJTU-SY run-to-failure bearings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.health_indicators import add_trend_features, snapshot_health_indicators
from src.io_xjtu import list_bearing_dirs, list_snapshot_csvs, load_snapshot_csv
from src.paths import XJTU_EPISODES_DIR


def build_episode(
    bearing_meta: dict,
    stride: int = 6,
    channel: str = "horizontal",
) -> pd.DataFrame:
    files = list_snapshot_csvs(bearing_meta["path"])
    if stride > 1:
        files = files[::stride]
    rpm = float(bearing_meta["rpm"])
    rows = []
    for i, path in enumerate(files):
        signal, sr = load_snapshot_csv(path, channel=channel)
        hi = snapshot_health_indicators(
            signal, sample_rate_hz=sr, rpm=rpm, channel="XJTU"
        )
        # 1-minute sampling in the raw set; stride stretches the clock.
        hours = float(i) * (stride / 60.0)
        rows.append(
            {
                "episode_id": bearing_meta["episode_id"],
                "set_id": bearing_meta["condition_id"],
                "bearing": bearing_meta["bearing"],
                "fault_label": "run_to_failure",
                "condition_dir": bearing_meta["condition_dir"],
                "rpm": rpm,
                "load_kn": bearing_meta["load_kn"],
                "step": i,
                "file_name": path.name,
                "timestamp": "",
                "hours_from_start": hours,
                **hi,
            }
        )
    rows = add_trend_features(rows)
    df = pd.DataFrame(rows)
    df["failure_step"] = len(df) - 1
    end_h = float(df["hours_from_start"].iloc[-1])
    df["hours_to_failure"] = end_h - df["hours_from_start"]
    df["is_failure_run"] = True
    df["is_failure"] = df["step"] == df["failure_step"]
    return df


def build_all_episodes(
    xjtu_root: Path | None = None,
    out_dir: Path | None = None,
    stride: int = 6,
) -> dict[str, pd.DataFrame]:
    dest = out_dir or XJTU_EPISODES_DIR
    dest.mkdir(parents=True, exist_ok=True)
    metas = list_bearing_dirs(xjtu_root)
    if not metas:
        raise FileNotFoundError("No XJTU bearing folders discovered")
    out: dict[str, pd.DataFrame] = {}
    for meta in metas:
        print(f"Building {meta['episode_id']} ({meta['n_snapshots']} snaps, stride={stride})...")
        df = build_episode(meta, stride=stride)
        path = dest / f"{meta['episode_id']}.csv"
        df.to_csv(path, index=False)
        out[meta["episode_id"]] = df
        print(f"  -> {path.name} steps={len(df)}")
    summary = pd.DataFrame(
        [
            {
                "episode_id": mid,
                "condition_id": int(df["set_id"].iloc[0]),
                "bearing": int(df["bearing"].iloc[0]),
                "rpm": float(df["rpm"].iloc[0]),
                "n_steps": len(df),
                "duration_hours": float(df["hours_from_start"].iloc[-1]),
                "path": str(dest / f"{mid}.csv"),
            }
            for mid, df in out.items()
        ]
    )
    summary.to_csv(dest / "index.csv", index=False)
    return out


def load_all_episodes(episodes_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    dest = episodes_dir or XJTU_EPISODES_DIR
    index = dest / "index.csv"
    if not index.exists():
        raise FileNotFoundError(f"Missing {index}; run scripts/download_xjtu.py")
    ids = pd.read_csv(index)["episode_id"].tolist()
    return {eid: pd.read_csv(dest / f"{eid}.csv") for eid in ids}
