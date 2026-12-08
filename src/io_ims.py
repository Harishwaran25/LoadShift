"""Load NASA IMS run-to-failure vibration snapshots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from src.paths import DATA_IMS, IMS_SAMPLE_RATE_HZ

# Primary (first) channel index per bearing for each set (0-based).
# Set 1 has 8 channels (x/y per bearing); Sets 2–3 have 4 channels.
SET_CHANNELS = {
    1: {1: 0, 2: 2, 3: 4, 4: 6},
    2: {1: 0, 2: 1, 3: 2, 4: 3},
    3: {1: 0, 2: 1, 3: 2, 4: 3},
}

SET_N_CHANNELS = {1: 8, 2: 4, 3: 4}

SET_DIR_NAMES = {
    1: ("1st_test", "1stTest", "set1", "Set1"),
    2: ("2nd_test", "2ndTest", "set2", "Set2"),
    3: ("3rd_test", "3rdTest", "set3", "Set3"),
}


def find_set_dir(ims_root: Path | None = None, set_id: int = 1) -> Path:
    root = ims_root or DATA_IMS
    candidates = []
    for name in SET_DIR_NAMES[set_id]:
        candidates.append(root / name)
        candidates.append(root / "IMS" / name)
        # NASA 3rd_test.rar often unpacks as 4th_test/txt
        if set_id == 3:
            candidates.append(root / "IMS" / "4th_test" / "txt")
            candidates.append(root / "4th_test" / "txt")
    # Also search one level deep for extracted layouts.
    if root.exists():
        for p in root.iterdir():
            if p.is_dir():
                for name in SET_DIR_NAMES[set_id]:
                    candidates.append(p / name)
                if set_id == 3:
                    candidates.append(p / "4th_test" / "txt")
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    raise FileNotFoundError(
        f"IMS set {set_id} directory not found under {root}. "
        "Run scripts/download_ims.py first."
    )


def parse_ims_timestamp(name: str) -> datetime | None:
    """Parse IMS filename like 2003.10.22.12.06.24 into datetime."""
    stem = Path(name).name
    parts = stem.split(".")
    if len(parts) < 6:
        return None
    try:
        y, mo, d, h, mi, s = (int(parts[i]) for i in range(6))
        return datetime(y, mo, d, h, mi, s)
    except ValueError:
        return None


def list_snapshot_files(set_dir: Path) -> list[Path]:
    files = [p for p in set_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
    # Prefer timestamp-named ASCII files; skip readmes.
    kept = []
    for p in files:
        if p.suffix.lower() in {".txt", ".pdf", ".doc", ".docx"}:
            continue
        if parse_ims_timestamp(p.name) is None and not p.name[0].isdigit():
            continue
        kept.append(p)

    def sort_key(p: Path):
        ts = parse_ims_timestamp(p.name)
        return (ts is None, ts or datetime.min, p.name)

    return sorted(kept, key=sort_key)


def channel_index(set_id: int, bearing: int) -> int:
    try:
        return SET_CHANNELS[set_id][bearing]
    except KeyError as exc:
        raise ValueError(f"Unknown set/bearing: set={set_id}, bearing={bearing}") from exc


def load_snapshot(
    path: Path,
    set_id: int,
    bearing: int | None = None,
    channel_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """
    Load one IMS ASCII snapshot.

    Returns (signal_float32, sample_rate_hz). Signal is the selected channel.
    """
    if channel_idx is None:
        if bearing is None:
            raise ValueError("Provide bearing or channel_idx")
        channel_idx = channel_index(set_id, bearing)
    n_ch = SET_N_CHANNELS[set_id]
    raw = np.loadtxt(path, dtype=np.float64)
    if raw.ndim == 1:
        # Some dumps are single-column interleaved or already one channel.
        if raw.size % n_ch == 0:
            raw = raw.reshape(-1, n_ch)
        else:
            raw = raw.reshape(-1, 1)
            channel_idx = 0
    if channel_idx >= raw.shape[1]:
        raise IndexError(
            f"Channel {channel_idx} out of range for {path.name} "
            f"(ncols={raw.shape[1]})"
        )
    signal = raw[:, channel_idx].astype(np.float32)
    return signal, IMS_SAMPLE_RATE_HZ
