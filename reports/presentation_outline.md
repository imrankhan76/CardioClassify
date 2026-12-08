# Presentation Outline: 8-10 Slides

## Slide 1 - Project Introduction
Cardiovascular Disease Classification Using Data Mining Techniques.

## Slide 2 - Problem Statement
Binary classification of cardiovascular disease status from demographic, anthropometric, lifestyle, and examination variables.

## Slide 3 - Dataset Overview
70,000 records, 13 original columns, balanced target counts, semicolon-separated CSV.

## Slide 4 - Data Preprocessing
Age conversion, duplicate and missing-value assessment, conservative validity screening, BMI feature engineering, and train/test leakage control.

## Slide 5 - Exploratory Data Analysis
Summarize target balance, blood pressure, cholesterol, glucose, lifestyle indicators, and the correlation heatmap. State that plots show associations.

## Slide 6 - Algorithms
Explain Logistic Regression, Decision Tree, and Random Forest pipelines and five-fold stratified cross-validation.

## Slide 7 - Evaluation Metrics
Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and why recall matters in a health-related use case.

## Slide 8 - Model Comparison
Use `outputs/results/model_comparison.csv`. Random Forest: test accuracy 0.7332, precision 0.7686, recall 0.6592, F1 0.7097, ROC-AUC 0.8018.

## Slide 9 - Results and Discussion
Random Forest had the highest ROC-AUC, but no model should be considered a clinical diagnostic system. Discuss false positives and false negatives.

## Slide 10 - Conclusion and Future Work
Summarize reproducible findings, limitations, external validation, cost-sensitive evaluation, calibration, and fair subgroup analysis.
