from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def age_to_years(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned["age_years"] = cleaned["age"] / 365.25
    return cleaned


def add_bmi(frame: pd.DataFrame) -> pd.DataFrame:
    engineered = frame.copy()
    height_m = engineered["height"].where(engineered["height"] > 0) / 100.0
    engineered["bmi"] = engineered["weight"] / (height_m.pow(2))
    return engineered


def clean_cardio_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply explicitly documented validity checks without deleting statistical outliers."""
    original = frame.copy()
    cleaned = age_to_years(original)

    initial_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    duplicate_ids = int(original["id"].duplicated().sum())

    valid_mask = (
        cleaned["height"].between(120, 220)
        & cleaned["weight"].between(30, 200)
        & cleaned["ap_hi"].between(70, 250)
        & cleaned["ap_lo"].between(40, 150)
        & cleaned["ap_hi"].ge(cleaned["ap_lo"])
        & cleaned["age_years"].between(18, 100)
        & cleaned["gender"].isin([1, 2])
        & cleaned["cholesterol"].isin([1, 2, 3])
        & cleaned["gluc"].isin([1, 2, 3])
        & cleaned["smoke"].isin([0, 1])
        & cleaned["alco"].isin([0, 1])
        & cleaned["active"].isin([0, 1])
    )
    invalid_rows = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].copy()
    cleaned = add_bmi(cleaned)

    audit = {
        "initial_rows": initial_rows,
        "duplicate_rows_removed": initial_rows - int(len(frame.drop_duplicates())),
        "duplicate_ids_in_original": duplicate_ids,
        "invalid_or_inconsistent_rows_removed": invalid_rows,
        "remaining_rows": len(cleaned),
        "cleaning_note": (
            "Conservative physiological validity bounds were applied. "
            "No interquartile-range outlier removal was used."
        ),
    }
    return cleaned, audit


def build_preprocessor(
    numeric_features: Iterable[str],
    categorical_features: Iterable[str],
    ordinal_features: Iterable[str] | None = None,
) -> ColumnTransformer:
    """Build a training-fitted preprocessing pipeline for model estimators."""
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = [
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
    if ordinal_features:
        ordinal_features = list(ordinal_features)
        ordinal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", categories="auto")),
            ]
        )
        transformers.append(("ordinal", ordinal_pipeline, ordinal_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")
