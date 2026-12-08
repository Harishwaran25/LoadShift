#!/usr/bin/env python3
"""Download XJTU-SY RTF bearings and build HI episode tables."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import DATA_XJTU, XJTU_EPISODES_DIR  # noqa: E402
from src.xjtu_episodes import build_all_episodes  # noqa: E402

HF_REPO = "DavidNguyen/XJTU-SY_Bearing_Datasets"
ZENODO_FILES = [
    (
        "35Hz12kN.rar",
        "https://zenodo.org/records/24373802/files/35Hz12kN.rar?download=1",
    ),
    (
        "37.5Hz11kN.rar",
        "https://zenodo.org/records/24373802/files/37.5Hz11kN.rar?download=1",
    ),
]


def _find_unrar() -> str | None:
    for candidate in (
        shutil.which("unrar"),
        str(ROOT / ".local" / "bin" / "unrar"),
        str(Path.home() / ".local" / "bin" / "unrar"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _extract_rar(archive: Path, dest: Path) -> None:
    unrar = _find_unrar()
    if not unrar:
        raise RuntimeError("unrar not found; needed to extract XJTU archives")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  extracting {archive.name} -> {dest}")
    subprocess.check_call([unrar, "x", "-o+", str(archive), str(dest)])


def try_huggingface(raw_dir: Path) -> bool:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub not installed; trying Zenodo…")
        return False
    print(f"Downloading Hugging Face dataset {HF_REPO} …")
    try:
        local = snapshot_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            local_dir=str(raw_dir / "hf"),
            local_dir_use_symlinks=False,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  HF download failed: {exc}")
        return False
    local_path = Path(local)
    # Multi-part rar under Data/
    parts = sorted(local_path.rglob("*.part01.rar")) + sorted(
        local_path.rglob("*part01.rar")
    )
    if not parts:
        # Maybe already extracted condition folders
        from src.io_xjtu import CONDITION_DIRS

        for p in local_path.rglob("*"):
            if p.is_dir() and p.name in CONDITION_DIRS:
                return True
        print("  HF snapshot has no part01.rar / condition dirs")
        return False
    part01 = parts[0]
    out = raw_dir / "extracted"
    _extract_rar(part01, out)
    return True


def try_zenodo(raw_dir: Path) -> bool:
    import urllib.request

    raw_dir.mkdir(parents=True, exist_ok=True)
    archives = []
    for name, url in ZENODO_FILES:
        dest = raw_dir / name
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"  skip (exists): {dest.name}")
        else:
            print(f"  downloading Zenodo {name}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "bearing-yamnet/1.0"})
                with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                tmp.replace(dest)
            except Exception as exc:  # noqa: BLE001
                print(f"  Zenodo failed for {name}: {exc}")
                if tmp.exists():
                    tmp.unlink()
                return False
        archives.append(dest)
    out = raw_dir / "extracted"
    for arch in archives:
        _extract_rar(arch, out)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    DATA_XJTU.mkdir(parents=True, exist_ok=True)
    raw_dir = DATA_XJTU / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        ok = try_huggingface(raw_dir)
        if not ok:
            ok = try_zenodo(raw_dir)
        if not ok:
            print(
                "Could not download XJTU-SY. Place extracted condition folders under "
                f"{raw_dir}/extracted (35Hz12kN, …) and re-run with --skip-download.",
                file=sys.stderr,
            )
            return 1

    print("Building XJTU episode HI tables…")
    # Prefer extracted, else raw/hf tree.
    try:
        build_all_episodes(xjtu_root=raw_dir / "extracted", stride=args.stride)
    except FileNotFoundError:
        build_all_episodes(xjtu_root=raw_dir, stride=args.stride)
    print(f"Episodes in {XJTU_EPISODES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
