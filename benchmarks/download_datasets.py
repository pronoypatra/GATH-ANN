#!/usr/bin/env python3
"""
Download benchmark datasets (SIFT1M and GIST1M) from Hugging Face for GATH-ANN evaluation.
"""

import os
from pathlib import Path
from huggingface_hub import snapshot_download
import tarfile
import shutil

DATASETS_DIR = Path(__file__).parent / "datasets"
DATASETS_DIR.mkdir(exist_ok=True)


def extract_archive(archive_path: Path, extract_to: Path):
    """Extract .tar.gz or .zip archives."""
    print(f"Extracting {archive_path}...")
    if archive_path.suffixes[-2:] == ['.tar', '.gz']:
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=extract_to)
    elif archive_path.suffix == ".zip":
        shutil.unpack_archive(str(archive_path), extract_to)
    else:
        print(f"Unknown archive format for {archive_path}")
        return
    print(f"Extracted to {extract_to}")
    archive_path.unlink(missing_ok=True)  # Remove archive after extraction


def download_sift1m():
    """
    Download SIFT1M dataset from Hugging Face:
    https://huggingface.co/datasets/qbo-odp/sift1m
    """
    dataset_dir = DATASETS_DIR / "sift1m"
    dataset_dir.mkdir(exist_ok=True)
    print("Downloading SIFT1M dataset from Hugging Face...")

    snapshot_download(
        repo_id="qbo-odp/sift1m",
        repo_type="dataset",
        local_dir=dataset_dir,
        local_dir_use_symlinks=False
    )

    print(f"SIFT1M dataset stored in: {dataset_dir}")


def download_gist1m():
    """
    Download GIST1M dataset from Hugging Face:
    https://huggingface.co/datasets/fzliu/gist1m
    """
    dataset_dir = DATASETS_DIR / "gist1m"
    dataset_dir.mkdir(exist_ok=True)
    print("Downloading GIST1M dataset from Hugging Face...")

    snapshot_dir = snapshot_download(
        repo_id="fzliu/gist1m",
        repo_type="dataset",
        local_dir=dataset_dir,
        local_dir_use_symlinks=False
    )

    # Extract gist.tar.gz if present
    tar_path = dataset_dir / "gist.tar.gz"
    if tar_path.exists():
        extract_archive(tar_path, dataset_dir)

    print(f"GIST1M dataset stored in: {dataset_dir}")


def main():
    print("==========================================")
    print("GATH-ANN Dataset Downloader (Hugging Face)")
    print("==========================================")

    download_sift1m()
    print("-" * 50)
    download_gist1m()

    print("\nAll datasets downloaded successfully!")
    print(f"Datasets stored in: {DATASETS_DIR}")


if __name__ == "__main__":
    main()
