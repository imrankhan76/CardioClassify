"""Load a saved project model and demonstrate one prediction."""
from pathlib import Path
import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    model_path = PROJECT_ROOT / "outputs" / "models" / "random_forest.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "No saved model found. Run `python src/run_project.py` first."
        )

    model = joblib.load(model_path)
    example = pd.DataFrame(
        [{
            "age_years": 50.0,
            "gender": 2,
            "height": 170,
            "weight": 75.0,
            "ap_hi": 120,
            "ap_lo": 80,
            "cholesterol": 1,
            "gluc": 1,
            "smoke": 0,
            "alco": 0,
            "active": 1,
            "bmi": 75.0 / (1.70 ** 2),
        }]
    )
    prediction = int(model.predict(example)[0])
    probability = float(model.predict_proba(example)[0, 1])
    print(f"Example predicted class: {prediction}")
    print(f"Example positive-class probability: {probability:.4f}")
    print("Educational demonstration only; not a clinical diagnostic tool.")


if __name__ == "__main__":
    main()
