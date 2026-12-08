from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_models(fitted_models: dict, X_test, y_test, cv_results: dict,
                    results_dir: Path, figures_dir: Path) -> pd.DataFrame:
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    reports = {}
    plt.figure(figsize=(8, 6))

    for name, model in fitted_models.items():
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        roc_auc = roc_auc_score(y_test, probabilities)

        rows.append({
            "model": name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "cv_roc_auc": cv_results[name]["best_cv_roc_auc"],
            "best_params": str(cv_results[name]["best_params"]),
        })
        reports[name] = classification_report(y_test, predictions, zero_division=0)

        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No disease", "Disease"],
                    yticklabels=["No disease", "Disease"])
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"
        plt.savefig(figures_dir / filename, dpi=160, bbox_inches="tight")
        plt.close()

        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
        plt.figure(1)
        plt.plot(false_positive_rate, true_positive_rate, label=f"{name} (AUC={roc_auc:.3f})")

    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    comparison.to_csv(results_dir / "model_comparison.csv", index=False)

    (results_dir / "classification_reports.txt").write_text(
        "\n\n".join(f"{name}\n{report}" for name, report in reports.items()),
        encoding="utf-8",
    )

    plt.figure(1)
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(figures_dir / "13_roc_curve_comparison.png", dpi=160, bbox_inches="tight")
    plt.close()

    return comparison
