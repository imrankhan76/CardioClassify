# Cardiovascular Disease Classification Using Data Mining Techniques

## 1. Title Page

**Project Title:** Cardiovascular Disease Classification Using Data Mining Techniques: A Comparative Study of Logistic Regression, Decision Tree, and Random Forest  
**Environment:** Python, Jupyter Notebook, VS Code, Windows  
**Status:** Educational data mining project  

## 2. Abstract

This project compared Logistic Regression, Decision Tree, and Random Forest classifiers on the public Cardiovascular Disease Dataset. The source contained 70,000 records and 13 columns. It had no missing values and no duplicate rows or duplicate IDs in the original file. Conservative physiological validity checks removed 1,388 inconsistent records, leaving 68,612 records. An 80/20 stratified split was used, and preprocessing was learned only from training data through scikit-learn pipelines. Five-fold training-only stratified cross-validation was used for hyperparameter selection. On the held-out test set, Random Forest had the highest ROC-AUC of 0.801751, followed by Logistic Regression at 0.792481 and Decision Tree at 0.791690. Random Forest also had the highest accuracy (0.733222) and F1-score (0.709698). These findings are associations in a public educational dataset, not evidence of clinical causation or diagnostic validity.

## 3. Introduction

Cardiovascular disease is an important public-health topic. Data mining can combine demographic, anthropometric, blood-pressure, lifestyle, and laboratory-category variables to identify patterns associated with recorded cardiovascular status. This project demonstrates classification and model comparison on a Kaggle dataset.

## 4. Problem Statement

Given observed records, predict the binary `cardio` target:

- `0`: no cardiovascular disease recorded.
- `1`: cardiovascular disease recorded.

The task is to compare interpretable and ensemble models and report results using clinically relevant metrics.

## 5. Project Objectives

1. Load and validate the source dataset.
2. Document data quality and cleaning decisions.
3. Explore patterns with readable visualizations.
4. Engineer age-in-years and BMI features.
5. Prevent leakage with training-fitted pipelines.
6. Compare three classifiers using a held-out test set.
7. Save reproducible models and project outputs.

## 6. Dataset Description

The source dataset has 70,000 rows and the columns `id`, `age`, `gender`, `height`, `weight`, `ap_hi`, `ap_lo`, `cholesterol`, `gluc`, `smoke`, `alco`, `active`, and `cardio`. The original target counts were 35,021 for class 0 and 34,979 for class 1. No missing values were measured in the original columns.

The gender field was modeled as a categorical code because the project did not use or assume meanings beyond the provided dataset structure.

## 7. Data Mining Methodology

The workflow used loading and validation, data understanding, cleaning, exploratory analysis, feature engineering, a stratified split, training-only cross-validation, held-out evaluation, and model persistence. The original `id` and original `age` columns were not used as predictors.

## 8. Data Preprocessing

Age was converted from days to years using 365.25. BMI was calculated as weight in kilograms divided by height in meters squared. Duplicate rows were checked and none were found. Duplicate IDs were checked and none were found.

A conservative validity filter required height from 120 to 220 cm, weight from 30 to 200 kg, systolic pressure from 70 to 250, diastolic pressure from 40 to 150, systolic pressure at least as large as diastolic pressure, age from 18 to 100 years, valid category codes, and valid binary indicators. This filter removed 1,388 records. Statistical outliers were not removed with IQR rules; the cleaning process records the decisions and row counts.

The 80/20 split was stratified with random state 42. Numeric median imputation and scaling, categorical imputation and one-hot encoding, and the model-specific estimators were combined in pipelines.

## 9. Exploratory Data Analysis

Generated figures cover target distribution, age distribution, age by target, gender code by target, height and weight distributions, blood-pressure distributions, cholesterol and glucose categories, smoking and alcohol indicators, physical activity, correlation, and BMI. The figures are saved in `outputs/figures/`. Observed visual patterns describe association, not causation.

## 10. Feature Engineering

- `age_years = age / 365.25`
- `bmi = weight / (height / 100)^2`
- Numeric: age in years, height, weight, systolic and diastolic pressure, BMI.
- Categorical/nominal: gender.
- Ordinal-coded categories: cholesterol and glucose.
- Binary: smoking, alcohol, and physical activity.

## 11. Machine Learning Algorithms

**Logistic Regression:** a linear probability model with standardized numeric features and encoded categorical features.

**Decision Tree:** a rule-based classifier using depth and leaf-size controls to reduce overfitting.

**Random Forest:** an ensemble of decision trees with controlled depth and leaf size, designed to reduce variance.

## 12. Experimental Setup

The project used 20% held-out test data and five-fold `StratifiedKFold` with shuffle and random state 42 for training-only model selection. GridSearchCV optimized ROC-AUC. The test set was not used for tuning. Best parameters were:

- Logistic Regression: `C = 1.0`
- Decision Tree: `max_depth = 5`, `min_samples_leaf = 20`
- Random Forest: `n_estimators = 100`, `max_depth = 10`, `min_samples_leaf = 2`

## 13. Results and Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.733222 | 0.768636 | 0.659155 | 0.709698 | 0.801751 | 0.799441 |
| Logistic Regression | 0.727683 | 0.757857 | 0.660627 | 0.705910 | 0.792481 | 0.791572 |
| Decision Tree | 0.729141 | 0.757286 | 0.665930 | 0.708676 | 0.791690 | 0.790782 |

Random Forest had the highest test ROC-AUC and accuracy. Logistic Regression had a slightly higher recall than Random Forest, while Decision Tree had the highest recall. Model choice should consider the intended cost of false negatives and false positives rather than accuracy alone.

### Confusion-Matrix Interpretation

- True negative: predicted no disease and actual class is no disease.
- False positive: predicted disease but actual class is no disease.
- False negative: predicted no disease but actual class is disease.
- True positive: predicted disease and actual class is disease.

In health-related classification, false negatives may delay attention to a person who should receive further evaluation, while false positives may create unnecessary follow-up. Recall is important but must be considered together with precision and clinical workflow.

## 14. Discussion

All three models produced broadly similar ROC-AUC values. Random Forest's small test advantage may reflect nonlinear interactions, but the held-out results do not establish that it is clinically superior. Decision Tree tuning favored a shallow tree, while Random Forest produced the strongest ranking performance.

## 15. Limitations

- The cleaning thresholds are project conventions and may exclude unusual but valid observations.
- The dataset is cross-sectional and may not represent the target population.
- No external validation cohort was used.
- The gender code meaning was not assumed beyond the supplied project context.
- Metrics depend on the fixed split and threshold.
- Associations in EDA do not establish causation.

## 16. Ethical Considerations

This project must not be used for individual diagnosis or treatment. It can be used for education and transparent methodological study. Future clinical use would require representative data, external validation, fairness assessment, calibration, privacy controls, and qualified clinical governance.

## 17. Conclusion

The complete pipeline produced reproducible preprocessing, EDA, model tuning, test evaluation, and saved models. Random Forest achieved the strongest held-out ROC-AUC in this run, but the result is an educational comparison rather than a clinically validated model.

## 18. Future Work

- Use probability calibration and threshold optimization based on explicit clinical costs.
- Add recall, specificity, precision-recall curves, and confidence intervals.
- Evaluate subgroup fairness.
- Test additional models and feature sets.
- Validate on external and prospective data.
- Investigate missingness and cleaning sensitivity.

## 19. References

1. Sulianova, Cardiovascular Disease Dataset, Kaggle: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
2. Scikit-learn developers, scikit-learn: machine learning in Python.
3. Pandas development team, pandas documentation.
4. Hunter et al., Matplotlib documentation.
