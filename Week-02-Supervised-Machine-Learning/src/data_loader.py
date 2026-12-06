"""Dataset loading helpers for Week 2."""
from __future__ import annotations
import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.datasets import load_diabetes

UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
UCI_FILENAME = "bank-additional-full.csv"


def download_bank_marketing(raw_dir: str | Path, timeout: int = 90) -> Path:
    """Download UCI Bank Marketing archive and return the full additional CSV."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / UCI_FILENAME
    if csv_path.exists() and csv_path.stat().st_size:
        return csv_path
    request = Request(UCI_URL, headers={"User-Agent": "AI-Pioneers-Internship-Week2/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Unable to download UCI Bank Marketing. Check internet access or download "
            f"bank+marketing.zip and extract {UCI_FILENAME} into {raw_dir}. Error: {exc}"
        ) from exc
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            member = next((name for name in archive.namelist() if name.endswith(UCI_FILENAME)), None)
            if member is None:
                raise FileNotFoundError(f"{UCI_FILENAME} is missing from the UCI archive")
            csv_path.write_bytes(archive.read(member))
    except zipfile.BadZipFile as exc:
        raise RuntimeError("The downloaded UCI response is not a valid ZIP archive") from exc
    return csv_path


def load_bank_marketing(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep=";", low_memory=False)
    if "y" not in frame.columns and "deposit" in frame.columns:
        frame = frame.rename(columns={"deposit": "y"})
    if "y" not in frame.columns:
        raise ValueError("Expected binary target column y")
    frame["y"] = frame["y"].astype(str).str.strip().str.lower()
    if not set(frame["y"].unique()).issubset({"yes", "no"}):
        raise ValueError("Expected target values yes/no")
    return frame


def load_regression_dataset():
    """Load the built-in 442-row Diabetes regression teaching dataset."""
    dataset = load_diabetes(as_frame=True, scaled=True)
    return dataset.data.copy(), dataset.target.copy(), dataset.DESCR
