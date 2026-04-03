from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, KAGGLE_COMPETITION, TEST_FILE, TRAIN_FILE


class KaggleDownloadError(RuntimeError):
    """Raised when Kaggle data download fails."""


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_competition_data() -> None:
    """
    Download competition files into the local data directory using Kaggle CLI.
    The user must have accepted the competition rules and configured kaggle.json.
    """
    ensure_directories()

    if TRAIN_FILE.exists() and TEST_FILE.exists():
        print("Dataset already exists in data/. Skipping download.")
        return

    print("Downloading dataset from Kaggle...")
    try:
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                KAGGLE_COMPETITION,
                "-p",
                str(DATA_DIR),
                "--force",
            ],
            check=True,
        )

        zip_path = DATA_DIR / f"{KAGGLE_COMPETITION}.zip"
        if zip_path.exists():
            subprocess.run(
                ["python", "-m", "zipfile", "-e", str(zip_path), str(DATA_DIR)],
                check=True,
            )
            zip_path.unlink(missing_ok=True)

    except subprocess.CalledProcessError as exc:
        raise KaggleDownloadError(
            "Could not download dataset from Kaggle. Make sure you accepted the competition rules and placed kaggle.json correctly."
        ) from exc


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        download_competition_data()

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)
    return train_df, test_df
