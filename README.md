# Missing-Data Imputation Benchmark on a Heart Disease Dataset

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/heart-disease-imputation-benchmark/blob/main/Heart_Disease_Imputation_Benchmark.ipynb)

How should missing clinical values be handled? This notebook compares row deletion with univariate (`SimpleImputer`) and multivariate (`IterativeImputer`) imputation on a 4,238-patient heart-disease dataset. The task is to predict 10-year coronary heart disease risk (`TenYearCHD`) with five classifiers.

## Results (repeated stratified 10-fold cross-validation, 3 repeats)

| Algorithm | Mean strategy |
|---|---|
| **Logistic Regression** | **0.855** |
| SVM | 0.848 |
| Random Forest | 0.847 |
| Gradient Boosting | 0.846 |
| KNN | 0.834 |

- The four imputation strategies (mean, median, most frequent, constant) are within **0.002** of each other, so **the algorithm matters far more than the imputation strategy**. Most columns are only about 2.5% missing (glucose about 9%).
- Imputation keeps all 4,238 patients, whereas row deletion keeps only 3,656 (14% discarded). Imputation runs inside a scikit-learn `Pipeline`, so test folds never leak into the imputed values.

## Honest caveat

Only about 15% of patients have the outcome, so a model that always predicts "no heart disease" already scores **0.848**. Accuracy is therefore a weak metric here: the best model beats that baseline by less than one point. Recall, ROC-AUC and class weighting are the natural next step (see *Next steps*).

## Next steps

- Report ROC-AUC, recall and the confusion matrix, not only accuracy.
- Use class weights or resampling for the imbalanced outcome.
- Try indicator features for *missingness itself* (e.g. glucose not measured), which can carry clinical signal.

## Data

`heart_disease.csv` is the public Framingham Heart Study teaching dataset (4,238 rows, 15 features + target), as distributed on Kaggle.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Heart_Disease_Imputation_Benchmark.ipynb
```

---
Course project, Machine Learning I, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
