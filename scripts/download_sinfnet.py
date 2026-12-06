
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

ZENODO_RECORD = "14991205"
ZENODO_FILES = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files"

ARCHIVES = {
    "amoeba": "Amoeba.tar.bz2",
    "cells": "Cells.tar.bz2",
    "nematodes": "Nematodes.tar.bz2",
    "nematodes_trophic_head": "Nematodes_Trophic_Head.tar.bz2",
    "nematodes_trophic_body": "Nematodes_Trophic_Body.tar.bz2",
    "protists": "Protists.tar.bz2",
}


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size <= 0:
        print(f"\r  {downloaded / 1e6:.1f} MB", end="", flush=True)
        return
    pct = min(100.0, downloaded * 100.0 / total_size)
    print(f"\r  {pct:5.1f}% ({downloaded / 1e6:.1f}/{total_size / 1e6:.1f} MB)", end="", flush=True)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name}")
    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()


def extract_archive(archive: Path, out_dir: Path) -> None:
    print(f"Extracting {archive.name} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tar:
        try:
            tar.extractall(out_dir, filter="data")
        except TypeError:
            tar.extractall(out_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download SinfNet image datasets from Zenodo")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/sinfnet"),
        help="Directory for archives and extracted files",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(ARCHIVES.keys()),
        default=list(ARCHIVES.keys()),
        help="Which archives to download (default: all image archives)",
    )
    parser.add_argument("--skip-extract", action="store_true", help="Only download, do not extract")
    parser.add_argument("--force", action="store_true", help="Re-download even if the archive exists")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    archives_dir = args.out / "archives"
    extracted_dir = args.out / "extracted"

    for name in args.datasets:
        filename = ARCHIVES[name]
        dest = archives_dir / filename
        url = f"{ZENODO_FILES}/{filename}/content"

        if dest.exists() and not args.force:
            print(f"Skip download (exists): {dest}")
        else:
            download_file(url, dest)

        if args.skip_extract:
            continue

        target = extracted_dir / name
        if target.exists() and any(target.iterdir()) and not args.force:
            print(f"Skip extract (exists): {target}")
            continue
        extract_archive(dest, target)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# example command: python download_sinfnet.py --datasets protists