#!/usr/bin/env python3
"""Download NASA IMS bearing data, write manifest, build HI episode tables.

NASA packages ASCII snapshots inside nested .rar files inside IMS.zip.
Requires ``unrar`` on PATH (or .local/bin/unrar).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ims_episodes import build_all_episodes, build_manifest  # noqa: E402
from src.paths import DATA_IMS  # noqa: E402

IMS_URL = "https://data.nasa.gov/docs/legacy/IMS.zip"


def download_zip(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  skip (exists): {dest}")
        return dest
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            print(f"  downloading {url} (attempt {attempt}/{retries})")
            req = urllib.request.Request(url, headers={"User-Agent": "bearing-yamnet/1.0"})
            with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size < 1_000_000:
                raise IOError(f"Downloaded file too small: {tmp.stat().st_size}")
            tmp.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            print(f"    retry after error: {exc}")
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _find_unrar() -> str | None:
    for candidate in (
        shutil.which("unrar"),
        str(ROOT / ".local" / "bin" / "unrar"),
        str(Path.home() / ".local" / "bin" / "unrar"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  extracting {zip_path.name} -> {dest}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)


def extract_rars(dest: Path) -> None:
    """Extract nested 1st/2nd/3rd_test.rar under dest/IMS/."""
    ims_dir = dest / "IMS"
    if not ims_dir.is_dir():
        ims_dir = dest
    unrar = _find_unrar()
    if unrar is None:
        raise RuntimeError(
            "unrar not found. Install unrar or place binary at .local/bin/unrar"
        )
    for rar_name in ("1st_test.rar", "2nd_test.rar", "3rd_test.rar"):
        rar_path = ims_dir / rar_name
        if not rar_path.exists():
            print(f"  missing {rar_path}")
            continue
        print(f"  unrar {rar_name}...")
        subprocess.run(
            [unrar, "x", "-o+", "-y", str(rar_path)],
            cwd=str(ims_dir),
            check=True,
        )
    # NASA's 3rd_test.rar historically unpacks as 4th_test/txt/
    third = ims_dir / "3rd_test"
    fourth_txt = ims_dir / "4th_test" / "txt"
    if not third.exists() and fourth_txt.is_dir():
        third.symlink_to(fourth_txt, target_is_directory=True)
        print(f"  linked {third} -> {fourth_txt}")


def sets_ready(dest: Path) -> bool:
    try:
        from src.io_ims import find_set_dir

        for s in (1, 2, 3):
            find_set_dir(dest, s)
        return True
    except FileNotFoundError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-episodes", action="store_true")
    parser.add_argument(
        "--stride",
        type=int,
        default=6,
        help="Keep every Nth snapshot when building episodes (6 ≈ 1 hour at 10-min interval)",
    )
    args = parser.parse_args()

    DATA_IMS.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_IMS / "IMS.zip"

    # Prefer project-local unrar
    local_unrar = ROOT / ".local" / "bin" / "unrar"
    if local_unrar.exists():
        os.environ["PATH"] = f"{local_unrar.parent}:{os.environ.get('PATH', '')}"

    if not args.skip_download and not zip_path.exists():
        try:
            download_zip(IMS_URL, zip_path)
        except Exception as exc:  # noqa: BLE001
            print(f"IMS download failed: {exc}", file=sys.stderr)
            return 1

    if not args.skip_extract and not sets_ready(DATA_IMS):
        try:
            if zip_path.exists():
                extract_zip(zip_path, DATA_IMS)
            extract_rars(DATA_IMS)
        except Exception as exc:  # noqa: BLE001
            print(f"IMS extract failed: {exc}", file=sys.stderr)
            return 1

    print("Building manifest...")
    try:
        manifest = build_manifest(DATA_IMS)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"  manifest rows={len(manifest)}")

    if not args.skip_episodes:
        build_all_episodes(ims_root=DATA_IMS, stride=args.stride)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
