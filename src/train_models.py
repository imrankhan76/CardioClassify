from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

try:
    from .preprocessing import build_preprocessor
except ImportError:
    from preprocessing import build_preprocessor


def train_and_evaluate(frame: pd.DataFrame, outputs_dir: Path, random_state: int = 42):
    target = "cardio"
    feature_columns = [
        "age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
        "cholesterol", "gluc", "smoke", "alco", "active", "bmi",
    ]
    X = frame[feature_columns]
    y = frame[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    processed_dir = outputs_dir.parent / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    X_test.to_csv(processed_dir / "test_data.csv", index=False)

    numeric = ["age_years", "height", "weight", "ap_hi", "ap_lo", "bmi"]
    categorical = ["gender"]
    ordinal = ["cholesterol", "gluc"]
    binary = ["smoke", "alco", "active"]

    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            {
                "classifier__C": [0.1, 1.0],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "classifier__max_depth": [5, 10],
                "classifier__min_samples_leaf": [5, 20],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {
                "classifier__n_estimators": [100],
                "classifier__max_depth": [10, None],
                "classifier__min_samples_leaf": [2, 5],
            },
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results = []
    fitted_models = {}
    cv_results = {}

    for name, (classifier, parameters) in models.items():
        preprocessor = build_preprocessor(
            numeric_features=numeric,
            categorical_features=categorical + binary,
            ordinal_features=ordinal,
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        search = GridSearchCV(
            pipeline,
            parameters,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        fitted_models[name] = search.best_estimator_
        cv_results[name] = {
            "best_params": search.best_params_,
            "best_cv_roc_auc": float(search.best_score_),
        }

        if name == "Random Forest":
            feature_names = search.best_estimator_.named_steps[
                "preprocessor"
            ].get_feature_names_out()
            importances = search.best_estimator_.named_steps[
                "classifier"
            ].feature_importances_
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": importances,
                }
            ).sort_values("importance", ascending=False).to_csv(
                outputs_dir / "results" / "random_forest_feature_importance.csv",
                index=False,
            )

        model_dir = outputs_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(search.best_estimator_, model_dir / filename)

    results_dir = outputs_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "cross_validation.json").write_text(
        json.dumps(cv_results, indent=2), encoding="utf-8"
    )

    return fitted_models, X_test, y_test, cv_results
