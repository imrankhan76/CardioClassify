# Cardiovascular Disease Classification Using Data Mining Techniques

This project compares Logistic Regression, Decision Tree, and Random Forest for classifying cardiovascular disease risk using the public Cardiovascular Disease Dataset from Kaggle.

> This is an educational data mining demonstration, not a clinical diagnostic system.

## Dataset

- Source: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
- Download `cardio_train.csv` and place it in `data/raw/`.
- The checked execution used 70,000 records with semicolon (`;`) separation.
- Target: `cardio` (0 = no recorded disease, 1 = recorded disease).
- Gender encoding: `1 = Female`, `2 = Male`; the dashboard shows labels and maps them to these trained model codes.

## Results

The final test-set comparison is in `outputs/results/model_comparison.csv`. The held-out test set contained 20% of the cleaned 68,612-record dataset. Random Forest produced the highest test ROC-AUC (0.801751), followed by Logistic Regression (0.792481) and Decision Tree (0.791690).

Model selection used training data and five-fold stratified cross-validation only. The test set was evaluated once after model selection.

## Project Structure

```text
Cardiovascular-Disease-DataMining/
  data/raw/
  data/processed/
  notebooks/
  src/
  outputs/figures/
  outputs/models/
  outputs/results/
  reports/
  requirements.txt
  README.md
```

## Windows Setup

```powershell
cd C:\Users\PMLS\Desktop\Cardiovascular-Disease-DataMining
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name cardiovascular-dm --display-name "Python (Cardiovascular DM)"
```

If script execution is blocked, enable the virtual environment for the current PowerShell session with:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Run the Project

Place `cardio_train.csv` in `data/raw/`, then run:

```powershell
python src/run_project.py
```

The pipeline loads and validates the data, saves cleaned data, creates EDA figures and summaries, performs cross-validation, evaluates models on the held-out test set, and saves joblib models.

Demonstrate one saved model prediction:

```powershell
python src/predict_example.py
```

## Open the Notebook

Open `notebooks/cardiovascular_analysis.ipynb` in VS Code and select the `Python (Cardiovascular DM)` kernel. Run all cells from top to bottom.

## Run the Streamlit Dashboard

After installing `requirements.txt`, open a VS Code terminal in the project folder and run:

```powershell
streamlit run app.py
```

Streamlit will open a local dashboard in the browser, normally at `http://localhost:8501`.

The dashboard provides:

- Dataset and project overview
- Actual test-set model metrics
- CSV upload and manual-sample prediction
- Model selection for Random Forest, Logistic Regression, or Decision Tree
- A downloadable CSV containing predictions and positive-class probabilities

## Outputs

- `outputs/results/dataset_quality_summary.csv`: missing values, duplicates, shape, target counts.
- `outputs/results/cleaning_audit.json`: before/after row counts and cleaning decisions.
- `outputs/results/model_comparison.csv`: held-out test metrics and cross-validation ROC-AUC.
- `outputs/results/cross_validation.json`: best parameters and training-only CV results.
- `outputs/results/random_forest_feature_importance.csv`: Random Forest feature importance.
- `outputs/figures/`: EDA, confusion matrix, and ROC comparison plots.
- `outputs/models/*.joblib`: complete pipelines containing preprocessing and estimators.
- `reports/final_report.md`: academic project report.

## Limitations

- The gender column is treated numerically without assuming its real-world meaning beyond the dataset documentation.
- The educational cleaning rules remove records outside conservative physiological bounds and may exclude valid unusual observations.
- Correlation and model association do not establish causation.
- A Kaggle classification result does not replace clinical assessment or medical advice.
