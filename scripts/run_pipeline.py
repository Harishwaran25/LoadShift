#!/usr/bin/env python3
"""Cache YAMNet features (DE+FE), train all models/protocols, write reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features_yamnet import cache_embeddings_for_recording  # noqa: E402
from src.io_mat import load_channel  # noqa: E402
from src.paths import DATA_FEATURES, DATA_RAW, METADATA_CSV, REPORTS_DIR  # noqa: E402
from src.splits import assert_metadata_ok  # noqa: E402
from src.train_eval import run_all  # noqa: E402


def cache_all(channels: list[str], overwrite: bool = False) -> None:
    meta = pd.read_csv(METADATA_CSV)
    assert_metadata_ok(meta)
    DATA_FEATURES.mkdir(parents=True, exist_ok=True)
    for channel in channels:
        for _, row in meta.iterrows():
            rid = str(row["recording_id"])
            path = DATA_RAW / str(row["file_name"])
            print(f"Caching YAMNet [{channel}] for {rid} ({path.name})...")
            try:
                signal, _ = load_channel(path, channel=channel)
            except KeyError as exc:
                print(f"  skip: {exc}")
                continue
            out = cache_embeddings_for_recording(
                rid,
                signal,
                sample_rate_hz=int(row["sample_rate_hz"]),
                channel=channel,
                overwrite=overwrite,
            )
            feats = np.load(out)
            print(f"  -> {out.name} shape={feats.shape}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite-features", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument(
        "--protocols",
        default="leave_one_load:DE,leave_one_severity:DE,leave_one_load:FE",
        help="Comma-separated protocol:channel list",
    )
    args = parser.parse_args()

    if not METADATA_CSV.exists():
        print("metadata.csv missing; run scripts/download_data.py first", file=sys.stderr)
        return 1

    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    channels = sorted({p.split(":")[1] for p in protocols})

    if not args.skip_cache:
        cache_all(channels=channels, overwrite=args.overwrite_features)

    if args.skip_train:
        return 0

    print("Training models...")
    summary = run_all(protocols=protocols)
    # Print primary comparison
    primary = summary.get("leave_one_load:DE", {})
    print(json.dumps(primary.get("models", {}), indent=2))
    print("McNemar:", json.dumps(primary.get("mcnemar", {}), indent=2))
    print(f"Reports written under {REPORTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
