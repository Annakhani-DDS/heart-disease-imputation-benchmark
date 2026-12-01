# Missing-Data Imputation Benchmark on a Heart Disease Dataset

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/heart-disease-imputation-benchmark/blob/main/Heart_Disease_Imputation_Benchmark.ipynb)

How should missing clinical values be handled, and how well can 10-year coronary heart disease (`TenYearCHD`) be predicted once they are? This notebook compares row deletion with univariate (`SimpleImputer`) and multivariate (`IterativeImputer`) imputation on a 4,238-patient heart-disease dataset, across five classifiers, inside scikit-learn `Pipeline`s with repeated stratified 10-fold cross-validation (3 repeats).

The notebook has two parts:

- **Part 1 (original assignment):** imputation strategies × classifiers, scored with accuracy only.
- **Part 2 (improvements):** a majority-class baseline, ROC-AUC / PR-AUC / recall / precision / F1, `IterativeImputer`, missingness indicators, class weighting, decision-threshold tuning inside cross-validation, calibration and feature importance.

## Results

### Part 1: accuracy only (original)

| Algorithm | Mean imputation, accuracy |
|---|---|
| **Logistic Regression** | **0.855** |
| SVM | 0.848 |
| Random Forest | 0.847 |
| Gradient Boosting | 0.846 |
| KNN | 0.834 |

The catch: only 15.2% of patients have the outcome, so **always predicting "no heart disease" also scores 0.848**.

### Part 2: clinically meaningful metrics (mean imputation, same CV)

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Majority baseline (always "no") | 0.500 | 0.152 | 0.000 | 0.000 | 0.000 | 0.848 |
| **Logistic Regression** | **0.726** | **0.353** | 0.079 | 0.677 | 0.139 | 0.855 |
| Gradient Boosting | 0.700 | 0.309 | 0.084 | 0.470 | 0.142 | 0.846 |
| Random Forest | 0.691 | 0.305 | 0.051 | 0.469 | 0.091 | 0.847 |
| KNN | 0.624 | 0.225 | 0.104 | 0.340 | 0.158 | 0.834 |
| SVM | 0.616 | 0.290 | 0.019 | 0.516 | 0.037 | 0.848 |

### Before → after (Logistic Regression + mean imputation)

| Setting | ROC-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| Before: default threshold 0.5 (Part 1 headline) | 0.726 | 0.079 | 0.677 | 0.139 | 0.855 |
| `class_weight="balanced"` | 0.726 | 0.669 | 0.267 | 0.381 | 0.671 |
| Threshold tuned in CV for F1 (≈0.18) | 0.726 | 0.576 | 0.293 | **0.387** | 0.724 |
| Threshold tuned in CV for recall ≥ 0.70 (≈0.115) | 0.726 | **0.784** | 0.231 | 0.357 | 0.571 |

Thresholds are chosen by an inner 5-fold CV on the training folds only (`TunedThresholdClassifierCV`), never on the test fold.

### Main findings

- **The models learn real signal**, which accuracy hid: Logistic Regression's ROC-AUC is 0.726 vs 0.500 for the baseline, and PR-AUC 0.353 vs 0.152. It is the best algorithm under every imputation strategy.
- **The imputation strategy barely matters.** Logistic Regression's ROC-AUC is 0.724–0.726 across mean, median, most-frequent, constant and iterative imputation; the fold-to-fold standard deviation is 0.032. Row deletion scores 0.732, but on a different, smaller set of 3,656 patients (582 discarded).
- **Missingness indicators did not help** (ROC-AUC change −0.006 to +0.005). Patients with unmeasured glucose had a slightly lower CHD rate (12.9% vs 15.4%).
- **Threshold tuning is what makes the model clinically useful:** recall rises from 0.079 to 0.576 (F1-optimal) or 0.784 (recall target). `class_weight="balanced"` gives a similar trade-off but distorts the predicted probabilities (Brier score 0.2102 vs 0.1165), so tuning the threshold of the unweighted model is preferred.
- **Strongest predictors** (odds ratio per standard deviation): age 1.70, systolic BP 1.36, cigarettes per day 1.29, male sex 1.28, glucose 1.17, matching the classic Framingham risk factors.

## Honest caveat

ROC-AUC of about 0.73 is modest. To catch about 79% of future CHD cases, the model flags about half of all patients, and roughly 3 of every 4 flagged patients will not develop CHD within 10 years. This is a screening-style risk ranking on a public teaching dataset, not a diagnostic tool, and it has not been validated on any other population. Feature effects are associations, not causes.

## Data

`heart_disease.csv` is the public Framingham Heart Study teaching dataset (4,238 rows, 15 features + target), as distributed on Kaggle. In a fresh Colab session the notebook downloads it from this repository automatically.

## Run it

Open in Colab with the badge above, or locally:

```bash
pip install -r requirements.txt
jupyter notebook Heart_Disease_Imputation_Benchmark.ipynb
```

The whole notebook runs in about 5 minutes on a 2-core CPU. All random seeds are fixed, so the numbers above are reproducible.

---
Course project, Machine Learning I, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
