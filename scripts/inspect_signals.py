#!/usr/bin/env python3
"""Plot healthy vs faulty vibration at the same motor load (Day 1 milestone)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_mat import load_drive_end  # noqa: E402
from src.paths import DATA_RAW, METADATA_CSV, REPORTS_DIR  # noqa: E402


def plot_pair(load_hp: int = 0, window_s: float = 0.1) -> Path:
    meta = pd.read_csv(METADATA_CSV)
    healthy = meta[(meta["class_label"] == "healthy") & (meta["load_hp"] == load_hp)].iloc[0]
    fault = meta[(meta["class_label"] == "inner_race") & (meta["load_hp"] == load_hp)].iloc[0]

    h_sig, h_key = load_drive_end(DATA_RAW / healthy["file_name"])
    f_sig, f_key = load_drive_end(DATA_RAW / fault["file_name"])
    sr = int(healthy["sample_rate_hz"])
    n = int(window_s * sr)

    ymin = float(min(h_sig[:n].min(), f_sig[:n].min()))
    ymax = float(max(h_sig[:n].max(), f_sig[:n].max()))
    t = np.arange(n) / sr

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    axes[0].plot(t, h_sig[:n])
    axes[0].set_title(
        f"{healthy['recording_id']} ({healthy['file_name']}, {h_key}) — {load_hp} HP"
    )
    axes[0].set_ylabel("Drive-end vibration")
    axes[0].set_ylim(ymin, ymax)

    axes[1].plot(t, f_sig[:n])
    axes[1].set_title(
        f"{fault['recording_id']} ({fault['file_name']}, {f_key}) — {load_hp} HP"
    )
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Drive-end vibration")
    axes[1].set_ylim(ymin, ymax)

    fig.tight_layout()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"inspect_healthy_vs_inner_race_{load_hp}hp.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)

    for label, sig, key, row in [
        ("healthy", h_sig, h_key, healthy),
        ("inner_race", f_sig, f_key, fault),
    ]:
        print(
            f"{label}: file={row['file_name']} id={row['recording_id']} "
            f"channel={key} duration_s={sig.size / sr:.2f} "
            f"finite={bool(np.isfinite(sig).all())} "
            f"min={sig.min():.4f} max={sig.max():.4f}"
        )
    print(f"Wrote {out}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-hp", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--window-s", type=float, default=0.1)
    args = parser.parse_args()
    if not METADATA_CSV.exists():
        print("metadata.csv missing; run scripts/download_data.py first", file=sys.stderr)
        return 1
    plot_pair(load_hp=args.load_hp, window_s=args.window_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
