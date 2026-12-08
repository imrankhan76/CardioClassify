# Viva Questions and Beginner-Friendly Answers

1. **What is the project objective?** To compare three classifiers for predicting the binary cardiovascular disease target in an educational dataset.
2. **What is the target variable?** `cardio`; 0 indicates no recorded disease and 1 indicates recorded disease.
3. **How many records were analyzed?** The source dataset contained 70,000 records; 68,612 remained after the documented validity screening.
4. **What file format was used?** A CSV separated by semicolons.
5. **Why convert age from days to years?** The source stores age in days, while age in years is easier to interpret and use.
6. **What is BMI?** Weight in kilograms divided by height in meters squared.
7. **Why remove `id` from predictors?** It is an identifier, not a biological or clinical feature, and it could act as an arbitrary index.
8. **What is a missing value?** An absent or null observation that must be identified or handled.
9. **Did this dataset contain missing values?** No missing values were found in the original 13 columns.
10. **Why split before preprocessing?** Learned preprocessing, such as scaling or imputation, must fit only on training data to prevent test-set leakage.
11. **What split was used?** 80% training and 20% testing, stratified, with random state 42.
12. **What is stratified splitting?** It preserves approximately the same class proportions in each split.
13. **What is cross-validation?** The training data is divided into folds, and models are repeatedly trained and validated on training-only folds.
14. **What is StratifiedKFold?** A five-fold cross-validation scheme that keeps class proportions in every fold.
15. **How does Logistic Regression work?** It estimates a probability with a sigmoid function and applies a classification threshold.
16. **How does a Decision Tree work?** It creates branching rules that split the feature space to reduce impurity or error.
17. **How does Random Forest work?** It combines predictions from multiple randomized decision trees.
18. **What is accuracy?** The fraction of all predictions that are correct.
19. **What is precision?** Of predicted positive cases, the fraction that are actually positive.
20. **What is recall?** Of actual positive cases, the fraction correctly identified.
21. **Why can recall be important in health?** It indicates how many actual positive cases are identified, but it should be balanced against false positives.
22. **What is F1-score?** The harmonic mean of precision and recall.
23. **What is ROC-AUC?** It summarizes ranking performance across classification thresholds; a value of 0.5 suggests chance-level ranking.
24. **What are true positives?** Positive records correctly predicted as positive.
25. **What are false negatives?** Actual positive records incorrectly predicted as negative.
26. **Why is accuracy alone insufficient?** It can hide poor recall or imbalanced error costs.
27. **Which model had the best held-out ROC-AUC?** Random Forest, with 0.801751.
28. **Can correlation prove causation?** No. Correlation only describes a measured association.
29. **What is data leakage?** Information from test or future data influencing model selection or preprocessing.
30. **Is this model clinically approved?** No. It is an educational data mining demonstration only.
