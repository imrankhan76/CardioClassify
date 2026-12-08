from pathlib import Path
from typing import Optional

import pandas as pd


EXPECTED_COLUMNS = [
    "id",
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "cardio",
]


def find_dataset(raw_dir: Path) -> Optional[Path]:
    """Find a CSV in raw_dir, preferring cardio_train.csv."""
    preferred = raw_dir / "cardio_train.csv"
    if preferred.exists():
        return preferred
    csv_files = sorted(raw_dir.glob("*.csv"))
    return csv_files[0] if csv_files else None


def load_dataset(raw_dir: Path) -> pd.DataFrame:
    """Load the Cardiovascular Disease CSV and validate its schema."""
    data_path = find_dataset(raw_dir)
    if data_path is None:
        raise FileNotFoundError(
            f"No CSV dataset found in {raw_dir}. Download cardio_train.csv "
            "from Kaggle and place it in data/raw/"
        )

    try:
        frame = pd.read_csv(data_path, sep=";")
    except Exception:
        frame = pd.read_csv(data_path)

    missing = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    extra = [column for column in frame.columns if column not in EXPECTED_COLUMNS]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if extra:
        frame = frame.drop(columns=extra)

    print(f"Loaded dataset: {data_path}")
    print(f"Shape: {frame.shape}")
    return frame
