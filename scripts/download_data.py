#!/usr/bin/env python3
"""Download CWRU 48 kHz drive-end recordings and write metadata.csv."""

from __future__ import annotations

import csv
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import DATA_RAW, METADATA_CSV  # noqa: E402

BASE_URL = "https://engineering.case.edu/sites/default/files/{file_num}.mat"

# Expanded set: 4 healthy + 3 fault sizes × 3 fault types × 4 loads = 40 recordings.
# Mixing severities under the same 4 class labels makes leave-one-load-out harder,
# so YAMNet vs baseline can actually diverge.
RECORDINGS = [
    # healthy (48 kHz baseline)
    {"recording_id": "Normal_0", "file_num": 97, "class_label": "healthy", "load_hp": 0, "fault_size_in": 0.0},
    {"recording_id": "Normal_1", "file_num": 98, "class_label": "healthy", "load_hp": 1, "fault_size_in": 0.0},
    {"recording_id": "Normal_2", "file_num": 99, "class_label": "healthy", "load_hp": 2, "fault_size_in": 0.0},
    {"recording_id": "Normal_3", "file_num": 100, "class_label": "healthy", "load_hp": 3, "fault_size_in": 0.0},
    # inner race
    {"recording_id": "IR007_0", "file_num": 109, "class_label": "inner_race", "load_hp": 0, "fault_size_in": 0.007},
    {"recording_id": "IR007_1", "file_num": 110, "class_label": "inner_race", "load_hp": 1, "fault_size_in": 0.007},
    {"recording_id": "IR007_2", "file_num": 111, "class_label": "inner_race", "load_hp": 2, "fault_size_in": 0.007},
    {"recording_id": "IR007_3", "file_num": 112, "class_label": "inner_race", "load_hp": 3, "fault_size_in": 0.007},
    {"recording_id": "IR014_0", "file_num": 174, "class_label": "inner_race", "load_hp": 0, "fault_size_in": 0.014},
    {"recording_id": "IR014_1", "file_num": 175, "class_label": "inner_race", "load_hp": 1, "fault_size_in": 0.014},
    {"recording_id": "IR014_2", "file_num": 176, "class_label": "inner_race", "load_hp": 2, "fault_size_in": 0.014},
    {"recording_id": "IR014_3", "file_num": 177, "class_label": "inner_race", "load_hp": 3, "fault_size_in": 0.014},
    {"recording_id": "IR021_0", "file_num": 213, "class_label": "inner_race", "load_hp": 0, "fault_size_in": 0.021},
    {"recording_id": "IR021_1", "file_num": 214, "class_label": "inner_race", "load_hp": 1, "fault_size_in": 0.021},
    {"recording_id": "IR021_2", "file_num": 215, "class_label": "inner_race", "load_hp": 2, "fault_size_in": 0.021},
    {"recording_id": "IR021_3", "file_num": 217, "class_label": "inner_race", "load_hp": 3, "fault_size_in": 0.021},
    # outer race @ 6 o'clock
    {"recording_id": "OR007_6_0", "file_num": 135, "class_label": "outer_race", "load_hp": 0, "fault_size_in": 0.007},
    {"recording_id": "OR007_6_1", "file_num": 136, "class_label": "outer_race", "load_hp": 1, "fault_size_in": 0.007},
    {"recording_id": "OR007_6_2", "file_num": 137, "class_label": "outer_race", "load_hp": 2, "fault_size_in": 0.007},
    {"recording_id": "OR007_6_3", "file_num": 138, "class_label": "outer_race", "load_hp": 3, "fault_size_in": 0.007},
    {"recording_id": "OR014_6_0", "file_num": 201, "class_label": "outer_race", "load_hp": 0, "fault_size_in": 0.014},
    {"recording_id": "OR014_6_1", "file_num": 202, "class_label": "outer_race", "load_hp": 1, "fault_size_in": 0.014},
    {"recording_id": "OR014_6_2", "file_num": 203, "class_label": "outer_race", "load_hp": 2, "fault_size_in": 0.014},
    {"recording_id": "OR014_6_3", "file_num": 204, "class_label": "outer_race", "load_hp": 3, "fault_size_in": 0.014},
    {"recording_id": "OR021_6_0", "file_num": 238, "class_label": "outer_race", "load_hp": 0, "fault_size_in": 0.021},
    {"recording_id": "OR021_6_1", "file_num": 239, "class_label": "outer_race", "load_hp": 1, "fault_size_in": 0.021},
    {"recording_id": "OR021_6_2", "file_num": 240, "class_label": "outer_race", "load_hp": 2, "fault_size_in": 0.021},
    {"recording_id": "OR021_6_3", "file_num": 241, "class_label": "outer_race", "load_hp": 3, "fault_size_in": 0.021},
    # ball
    {"recording_id": "B007_0", "file_num": 122, "class_label": "ball_fault", "load_hp": 0, "fault_size_in": 0.007},
    {"recording_id": "B007_1", "file_num": 123, "class_label": "ball_fault", "load_hp": 1, "fault_size_in": 0.007},
    {"recording_id": "B007_2", "file_num": 124, "class_label": "ball_fault", "load_hp": 2, "fault_size_in": 0.007},
    {"recording_id": "B007_3", "file_num": 125, "class_label": "ball_fault", "load_hp": 3, "fault_size_in": 0.007},
    {"recording_id": "B014_0", "file_num": 189, "class_label": "ball_fault", "load_hp": 0, "fault_size_in": 0.014},
    {"recording_id": "B014_1", "file_num": 190, "class_label": "ball_fault", "load_hp": 1, "fault_size_in": 0.014},
    {"recording_id": "B014_2", "file_num": 191, "class_label": "ball_fault", "load_hp": 2, "fault_size_in": 0.014},
    {"recording_id": "B014_3", "file_num": 192, "class_label": "ball_fault", "load_hp": 3, "fault_size_in": 0.014},
    {"recording_id": "B021_0", "file_num": 226, "class_label": "ball_fault", "load_hp": 0, "fault_size_in": 0.021},
    {"recording_id": "B021_1", "file_num": 227, "class_label": "ball_fault", "load_hp": 1, "fault_size_in": 0.021},
    {"recording_id": "B021_2", "file_num": 228, "class_label": "ball_fault", "load_hp": 2, "fault_size_in": 0.021},
    {"recording_id": "B021_3", "file_num": 229, "class_label": "ball_fault", "load_hp": 3, "fault_size_in": 0.021},
]


def download_file(url: str, dest: Path, retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"  skip (exists): {dest.name}")
        return
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            print(f"  downloading {url} -> {dest.name} (attempt {attempt}/{retries})")
            req = urllib.request.Request(
                url, headers={"User-Agent": "bearing-yamnet/1.0"}
            )
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size < 100_000:
                raise IOError(f"Downloaded file too small: {tmp.stat().st_size} bytes")
            tmp.replace(dest)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            print(f"    retry after error: {exc}")
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def main() -> int:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in RECORDINGS:
        file_name = f"{rec['file_num']}.mat"
        dest = DATA_RAW / file_name
        url = BASE_URL.format(file_num=rec["file_num"])
        try:
            download_file(url, dest)
        except Exception as exc:  # noqa: BLE001
            print(f"Failed to download {url}: {exc}", file=sys.stderr)
            return 1
        rows.append(
            {
                "file_name": file_name,
                "recording_id": rec["recording_id"],
                "class_label": rec["class_label"],
                "load_hp": rec["load_hp"],
                "fault_size_in": rec["fault_size_in"],
                "sample_rate_hz": 48000,
                "sensor_channel": "DE",
                "cwru_file_num": rec["file_num"],
            }
        )

    fieldnames = [
        "file_name",
        "recording_id",
        "class_label",
        "load_hp",
        "fault_size_in",
        "sample_rate_hz",
        "sensor_channel",
        "cwru_file_num",
    ]
    with open(METADATA_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {METADATA_CSV} ({len(rows)} recordings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
