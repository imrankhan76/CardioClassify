"""End-to-end project runner."""
from pathlib import Path
import json

import pandas as pd

from data_loader import load_dataset
from preprocessing import clean_cardio_data
from eda import save_data_understanding
from visualization import create_eda_figures
from train_models import train_and_evaluate
from evaluation import evaluate_models


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    frame = load_dataset(RAW_DIR)
    quality = save_data_understanding(frame, RESULTS_DIR)

    cleaned, audit = clean_cardio_data(frame)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_DIR / "cardio_processed.csv", index=False)
    (RESULTS_DIR / "cleaning_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    interpretations = create_eda_figures(cleaned, FIGURES_DIR)
    (RESULTS_DIR / "visualization_interpretations.json").write_text(
        json.dumps(interpretations, indent=2), encoding="utf-8"
    )

    fitted_models, X_test, y_test, cv_results = train_and_evaluate(
        cleaned, OUTPUTS_DIR
    )
    comparison = evaluate_models(
        fitted_models,
        X_test,
        y_test,
        cv_results,
        RESULTS_DIR,
        FIGURES_DIR,
    )

    print("\nCleaning audit:")
    print(json.dumps(audit, indent=2))
    print("\nData quality:")
    print(json.dumps(quality, indent=2))
    print("\nModel comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
