"""Load XJTU-SY run-to-failure snapshot CSVs."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.paths import DATA_XJTU, XJTU_SAMPLE_RATE_HZ

CONDITION_DIRS = {
    "35Hz12kN": {"rpm": 2100.0, "load_kn": 12.0, "condition_id": 1},
    "37.5Hz11kN": {"rpm": 2250.0, "load_kn": 11.0, "condition_id": 2},
    "40Hz10kN": {"rpm": 2400.0, "load_kn": 10.0, "condition_id": 3},
}

_BEARING_RE = re.compile(r"Bearing\s*(\d+)[_\-](\d+)", re.I)


def find_xjtu_root(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else DATA_XJTU
    candidates = [
        base / "raw",
        base / "XJTU-SY_Bearing_Datasets",
        base / "XJTU-SY",
        base,
    ]
    # Also search one level for condition folders.
    for c in list(candidates):
        if not c.exists():
            continue
        for name in CONDITION_DIRS:
            if (c / name).is_dir():
                return c.resolve()
        for child in c.iterdir() if c.is_dir() else []:
            if child.is_dir():
                for name in CONDITION_DIRS:
                    if (child / name).is_dir():
                        return child.resolve()
    raise FileNotFoundError(
        f"XJTU-SY condition folders not found under {base}. "
        "Run scripts/download_xjtu.py first."
    )


def list_bearing_dirs(xjtu_root: Path | None = None) -> list[dict]:
    root = find_xjtu_root(xjtu_root)
    found = []
    for cond_name, meta in CONDITION_DIRS.items():
        cond_dir = root / cond_name
        if not cond_dir.is_dir():
            continue
        for bearing_dir in sorted(cond_dir.iterdir()):
            if not bearing_dir.is_dir():
                continue
            m = _BEARING_RE.search(bearing_dir.name.replace(" ", ""))
            if not m:
                # Accept Bearing1_1 style already
                m = re.search(r"(\d+)[_\-](\d+)", bearing_dir.name)
            if not m:
                continue
            cond_id = int(m.group(1))
            bearing_id = int(m.group(2))
            csvs = list_snapshot_csvs(bearing_dir)
            if not csvs:
                continue
            found.append(
                {
                    "episode_id": f"xjtu_c{meta['condition_id']}_b{bearing_id}",
                    "condition_dir": cond_name,
                    "condition_id": meta["condition_id"],
                    "bearing": bearing_id,
                    "rpm": meta["rpm"],
                    "load_kn": meta["load_kn"],
                    "path": bearing_dir,
                    "n_snapshots": len(csvs),
                }
            )
    return found


def list_snapshot_csvs(bearing_dir: Path) -> list[Path]:
    files = [
        p
        for p in bearing_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv"
    ]

    def key(p: Path):
        stem = p.stem
        try:
            return int(stem)
        except ValueError:
            return stem

    return sorted(files, key=key)


def load_snapshot_csv(path: Path, channel: str = "horizontal") -> tuple[np.ndarray, int]:
    """Load one XJTU CSV (col0 horizontal, col1 vertical)."""
    try:
        data = np.loadtxt(path, delimiter=",", dtype=np.float64)
    except ValueError:
        # Some releases include a header row.
        data = np.loadtxt(path, delimiter=",", dtype=np.float64, skiprows=1)
    if data.ndim == 1:
        sig = data.astype(np.float32)
    else:
        col = 0 if channel.lower().startswith("h") else 1
        col = min(col, data.shape[1] - 1)
        sig = data[:, col].astype(np.float32)
    return sig, XJTU_SAMPLE_RATE_HZ
