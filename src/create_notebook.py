from pathlib import Path
import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


def main() -> None:
    notebook = nbf.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": "Python (Cardiovascular DM)",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python"}

    notebook.cells = [
        markdown("# Cardiovascular Disease Classification\n\n"
                 "This notebook performs an end-to-end educational data mining workflow."),
        code("from pathlib import Path\n"
             "import json\n"
             "import pandas as pd\n"
             "import matplotlib.pyplot as plt\n"
             "import seaborn as sns\n"
             "\n"
             "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
             "import sys\n"
             "sys.path.insert(0, str(PROJECT_ROOT))\n"
             "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n"
             "sns.set_theme(style='whitegrid')"),
        markdown("## 1. Imports and Project Configuration\n"
                 "Reusable project modules keep loading, cleaning, plotting, training, and evaluation consistent."),
        code("from src.data_loader import load_dataset\n"
             "from src.preprocessing import clean_cardio_data\n"
             "from src.eda import save_data_understanding\n"
             "from src.visualization import create_eda_figures\n"
             "from src.train_models import train_and_evaluate\n"
             "from src.evaluation import evaluate_models\n"
             "\n"
             "RAW_DIR = PROJECT_ROOT / 'data' / 'raw'\n"
             "PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'\n"
             "RESULTS_DIR = PROJECT_ROOT / 'outputs' / 'results'\n"
             "FIGURES_DIR = PROJECT_ROOT / 'outputs' / 'figures'\n"
             "OUTPUTS_DIR = PROJECT_ROOT / 'outputs'"),
        markdown("## 2. Dataset Loading\n"
                 "The loader detects `cardio_train.csv`, supports semicolon-separated input, and validates required columns."),
        code("df = load_dataset(RAW_DIR)\n"
             "df.shape"),
        markdown("## 3. Dataset Inspection"),
        code("display(df.head())\n"
             "display(df.tail())\n"
             "display(df.dtypes)\n"
             "display(df.describe(include='all').transpose())"),
        markdown("## 4. Data Quality Assessment"),
        code("quality = save_data_understanding(df, RESULTS_DIR)\n"
             "quality"),
        code("print('Missing values:')\n"
             "display(df.isna().sum())\n"
             "print('Duplicate rows:', df.duplicated().sum())\n"
             "print('Duplicate IDs:', df['id'].duplicated().sum())\n"
             "display(df['cardio'].value_counts().sort_index())"),
        markdown("## 5. Cleaning and Preprocessing\n"
                 "The original dataset is not modified. Cleaning converts age to years, screens documented physiological validity bounds, and creates BMI."),
        code("cleaned, cleaning_audit = clean_cardio_data(df)\n"
             "cleaning_audit"),
        code("PROCESSED_DIR.mkdir(parents=True, exist_ok=True)\n"
             "cleaned.to_csv(PROCESSED_DIR / 'cardio_processed.csv', index=False)\n"
             "cleaned.shape"),
        markdown("## 6. Exploratory Data Analysis\n"
                 "The next cell creates and saves the required professional EDA plots. Interpretations describe associations, not causation."),
        code("interpretations = create_eda_figures(cleaned, FIGURES_DIR)\n"
             "pd.DataFrame({'plot': list(interpretations.keys()), 'interpretation': list(interpretations.values())})"),
        code("from IPython.display import Image, display\n"
             "display(Image(filename=str(FIGURES_DIR / '01_target_distribution.png')))\n"
             "display(Image(filename=str(FIGURES_DIR / '11_correlation_heatmap.png')))"),
        markdown("## 7. Feature Engineering\n"
                 "`age_years` and `bmi` are model features. `id` and the original `age` column are excluded from prediction."),
        code("cleaned[['age_years', 'height', 'weight', 'bmi', 'cardio']].head()"),
        markdown("## 8. Train/Test Split and Model Training\n"
                 "An 80/20 stratified split is performed before model-selection cross-validation. Preprocessing pipelines fit only on training folds."),
        code("fitted_models, X_test, y_test, cv_results = train_and_evaluate(cleaned, OUTPUTS_DIR)\n"
             "pd.DataFrame(cv_results).T"),
        markdown("## 9. Held-Out Test Evaluation"),
        code("comparison = evaluate_models(fitted_models, X_test, y_test, cv_results,\n"
             "                            RESULTS_DIR, FIGURES_DIR)\n"
             "comparison"),
        code("display(Image(filename=str(FIGURES_DIR / '13_roc_curve_comparison.png')))"),
        markdown("## 10. Conclusion\n"
                 "Compare models using held-out accuracy, precision, recall, F1, and ROC-AUC. Do not treat the result as a clinical diagnosis."),
        code("print(comparison.to_string(index=False))"),
    ]

    output_path = PROJECT_ROOT / "notebooks" / "cardiovascular_analysis.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output_path)
    print(f"Created {output_path}")


if __name__ == "__main__":
    main()
