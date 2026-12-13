# StaySignal evaluation results

Dataset: WA_Fn-UseC_-HR-Employee-Attrition.csv, 1470 rows. Stratified 80/20 split, 5-fold CV on the training part only.
Model selection uses CV PR-AUC (never the test set). Test metrics are computed once.
Indicative only: one public dataset, one split, untuned models.

## Protected attributes EXCLUDED from features (default)

Attrition base rate: 16.1% (a no-skill model has PR-AUC about this value). Test set: 294 employees, 47 leavers.

| Model               |   CV PR-AUC |   CV PR-AUC sd |   CV ROC-AUC |   Test ROC-AUC |   Test PR-AUC |   Brier |   Threshold |   Precision |   Recall |    F1 |
|:--------------------|------------:|---------------:|-------------:|---------------:|--------------:|--------:|------------:|------------:|---------:|------:|
| Logistic Regression |       0.637 |          0.05  |        0.837 |          0.798 |         0.584 |   0.099 |       0.407 |       0.613 |    0.404 | 0.487 |
| Random Forest       |       0.561 |          0.053 |        0.804 |          0.786 |         0.447 |   0.111 |       0.233 |       0.469 |    0.638 | 0.541 |
| Gradient Boosting   |       0.594 |          0.035 |        0.816 |          0.805 |         0.486 |   0.108 |       0.268 |       0.469 |    0.489 | 0.479 |

Selected model (by CV PR-AUC): **Logistic Regression**. Decision threshold 0.41 (max F1 on out-of-fold training predictions).
Bootstrap 95% CI on test ROC-AUC: 0.72 to 0.87; test PR-AUC: 0.43 to 0.71. Wide intervals = small test set.

Confusion matrix at that threshold: TP=19, FP=12, FN=28, TN=235.

### Risk band validation (illustrative cut points 0.20 / 0.40)

| Risk band   |   Employees |   Actual leavers |   Observed attrition rate |
|:------------|------------:|-----------------:|--------------------------:|
| Low         |         222 |               17 |                     0.077 |
| Medium      |          40 |               10 |                     0.25  |
| High        |          32 |               20 |                     0.625 |

If higher bands do not show higher observed attrition, the bands are not meaningful.

### Top 10 factors by mean |SHAP| (associations learned by the model, not causes)

|                         |   mean |SHAP| |
|:------------------------|--------------:|
| OverTime                |        0.6838 |
| TotalWorkingYears       |        0.6509 |
| StockOptionLevel        |        0.4568 |
| EnvironmentSatisfaction |        0.4108 |
| JobRole                 |        0.3881 |
| YearsSinceLastPromotion |        0.3742 |
| JobSatisfaction         |        0.3531 |
| NumCompaniesWorked      |        0.3311 |
| JobInvolvement          |        0.3257 |
| YearsInCurrentRole      |        0.3138 |

### Performance by group (selected model, test set)

**Gender**

| group   |   n |   leavers |   observed rate |   mean predicted risk |   flagged rate |   recall |   ROC-AUC | note   |
|:--------|----:|----------:|----------------:|----------------------:|---------------:|---------:|----------:|:-------|
| Female  | 116 |        16 |           0.138 |                 0.158 |          0.121 |    0.5   |     0.763 |        |
| Male    | 178 |        31 |           0.174 |                 0.144 |          0.096 |    0.355 |     0.827 |        |

**AgeBand**

| group   |   n |   leavers |   observed rate |   mean predicted risk |   flagged rate |   recall |   ROC-AUC | note   |
|:--------|----:|----------:|----------------:|----------------------:|---------------:|---------:|----------:|:-------|
| 30-39   | 125 |        14 |           0.112 |                 0.14  |          0.072 |    0.5   |     0.865 |        |
| 40+     | 101 |        16 |           0.158 |                 0.111 |          0.079 |    0.25  |     0.739 |        |
| <30     |  68 |        17 |           0.25  |                 0.225 |          0.206 |    0.471 |     0.805 |        |

**MaritalStatus**

| group    |   n |   leavers |   observed rate |   mean predicted risk |   flagged rate |   recall |   ROC-AUC | note                              |
|:---------|----:|----------:|----------------:|----------------------:|---------------:|---------:|----------:|:----------------------------------|
| Divorced |  64 |         4 |           0.062 |                 0.083 |          0.016 |    0.25  |     0.983 | too small for reliable comparison |
| Married  | 133 |        18 |           0.135 |                 0.128 |          0.06  |    0.278 |     0.72  |                                   |
| Single   |  97 |        25 |           0.258 |                 0.222 |          0.227 |    0.52  |     0.788 |                                   |

Small groups give noisy numbers. This is a descriptive check, not a validated fairness audit.

## Protected attributes INCLUDED (comparison only)

Attrition base rate: 16.1% (a no-skill model has PR-AUC about this value). Test set: 294 employees, 47 leavers.

| Model               |   CV PR-AUC |   CV PR-AUC sd |   CV ROC-AUC |   Test ROC-AUC |   Test PR-AUC |   Brier |   Threshold |   Precision |   Recall |    F1 |
|:--------------------|------------:|---------------:|-------------:|---------------:|--------------:|--------:|------------:|------------:|---------:|------:|
| Logistic Regression |       0.654 |          0.056 |        0.839 |          0.814 |         0.592 |   0.098 |       0.359 |       0.579 |    0.468 | 0.518 |
| Random Forest       |       0.565 |          0.07  |        0.813 |          0.783 |         0.434 |   0.112 |       0.207 |       0.41  |    0.681 | 0.512 |
| Gradient Boosting   |       0.597 |          0.029 |        0.815 |          0.805 |         0.494 |   0.108 |       0.243 |       0.456 |    0.553 | 0.5   |

Selected model (by CV PR-AUC): **Logistic Regression**. Decision threshold 0.36 (max F1 on out-of-fold training predictions).
Bootstrap 95% CI on test ROC-AUC: 0.73 to 0.88; test PR-AUC: 0.45 to 0.71. Wide intervals = small test set.

Confusion matrix at that threshold: TP=22, FP=16, FN=25, TN=231.

## Failure analysis (fill in after reading the tables)

- Does the best model clearly beat the no-skill PR-AUC baseline, and is the CI wide?
- Do the risk bands separate observed attrition rates?
- Does including protected attributes change performance? Does the excluded model still differ across groups (proxies)?
- Which top SHAP factors look plausible, and which could be artefacts (e.g. tenure measured at exit for leavers)?
