# Titanic — A Matter of Class
### End-to-End Binary Classification | Survival Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A complete machine learning pipeline — from raw data through exploratory analysis, feature engineering, model comparison, hyperparameter tuning, threshold optimization, and SHAP-based interpretation — applied to the classic Titanic survival dataset.

---

## Business Problem

The sinking of the RMS Titanic on April 15, 1912 resulted in the deaths of over 1,500 people. Survival was not random: access to lifeboats, passenger class, age, and gender all played measurable roles in who lived and who died.

While the Titanic is a historical case study, the underlying problem — **predicting an adverse binary outcome from structured demographic and contextual features** — maps directly onto real-world risk assessment and decision-support systems:

| Domain | Analogous Task |
|---|---|
| Healthcare | Predicting patient readmission or ICU mortality |
| Finance | Credit default scoring and fraud detection |
| Insurance | Claim likelihood and risk tier assignment |
| HR / People Analytics | Predicting employee attrition |

This project treats the Titanic task as a realistic classification problem, applying the same rigorous methodology used in production ML workflows: proper cross-validation, metric-aware model selection, calibrated probability thresholds, and model explainability.

---

## Objectives

1. **Predict** which passengers survived using demographic and ticket features.
2. **Compare** a diverse set of classifiers under consistent cross-validation conditions.
3. **Tune** the best-performing model with a principled hyperparameter search.
4. **Optimize** the classification threshold using precision–recall trade-off analysis.
5. **Interpret** model predictions globally and locally using SHAP values.
6. **Communicate** findings clearly for both technical and non-technical audiences.

---

## Dataset

| Property | Detail |
|---|---|
| **Source** | [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) / `titanic3.csv` via Vanderbilt Biostatistics |
| **Observations** | 1,309 passengers |
| **Target variable** | `survived` — `1` = Survived, `0` = Did not survive |
| **Class balance** | ~38% positive (survived) / ~62% negative |

### Features

**Numerical**

| Feature | Description |
|---|---|
| `age` | Passenger age in years |
| `fare` | Ticket price (GBP) |
| `sibsp` | Number of siblings / spouses aboard |
| `parch` | Number of parents / children aboard |

**Categorical**

| Feature | Description |
|---|---|
| `pclass` | Ticket class — 1st, 2nd, or 3rd (ordinal proxy for socioeconomic status) |
| `sex` | Passenger sex |
| `embarked` | Port of embarkation — Cherbourg (C), Queenstown (Q), Southampton (S) |
| `cabin` | Cabin number (high missingness; deck letter extracted as engineered feature) |

---

## Project Structure

```
titanic-a-matter-of-class/
│
├── data/                        # Raw and processed data files
│   └── titanic3.csv             # Source dataset (do not modify)
│
├── models/                      # Serialised trained models (.pkl / .joblib)
│
├── notebooks/                   # Ordered Jupyter notebooks
│   ├── 01_eda.ipynb             # Exploratory data analysis & visualisation
│   └── 02_modeling.ipynb        # Full modelling pipeline
│
├── src/                         # Reusable Python modules
│   ├── pipeline.py              # Sklearn ColumnTransformer + Pipeline assembly
│   ├── models.py                # Classifier definitions and hyperparameter grids
│   ├── plots.py                 # Plotting helpers (ROC, confusion matrix, SHAP)
│   └── utils.py                 # Cross-validation, metrics, threshold utilities
│
├── results/                     # Exported figures, metric tables, and reports
│
├── README.md
└── LICENSE
```

**Folder purposes**

- **`data/`** — Immutable raw data. All transformations happen in-memory via the pipeline; the source file is never overwritten.
- **`models/`** — Persisted trained models for reproducibility and downstream use without retraining.
- **`notebooks/`** — Narrative-first Jupyter notebooks that walk through EDA and modelling sequentially. Each notebook is self-contained and numbered to indicate execution order.
- **`src/`** — Production-style Python modules that separate concerns: pipeline construction, model configuration, visualisation, and utility functions are each in their own file for testability and reuse.
- **`results/`** — All output artefacts: confusion matrices, ROC curves, SHAP plots, and the final metrics comparison table.

---

## Methodology

```
Raw Data
   │
   ▼
Exploratory Data Analysis (EDA)
   │  Univariate distributions, bivariate survival rates,
   │  missing-value audit, correlation analysis
   │
   ▼
Preprocessing
   │  Imputation (median / mode / 'Unknown'), scaling (StandardScaler),
   │  one-hot encoding (categorical), ordinal encoding (pclass)
   │
   ▼
Feature Engineering
   │  title extracted from name, deck from cabin, family_size = sibsp + parch + 1,
   │  is_alone flag, fare_bin (pd.qcut), age_bin (pd.cut)
   │
   ▼
Cross-Validation Benchmark
   │  Stratified 5-fold CV on all candidate models,
   │  ROC AUC as primary selection criterion
   │
   ▼
Model Comparison
   │  Side-by-side metric table (accuracy, precision, recall, F1, AUC),
   │  box plots of fold-level score variance
   │
   ▼
Hyperparameter Tuning
   │  RandomizedSearchCV on the best model(s);
   │  nested CV for unbiased generalisation estimate
   │
   ▼
Threshold Selection
   │  Precision–Recall curve analysis;
   │  threshold chosen to balance false-positive / false-negative cost
   │
   ▼
Final Evaluation
   │  Held-out test set: confusion matrix, classification report,
   │  calibration curve, ROC curve
   │
   ▼
Interpretation
      Global: SHAP summary plot, mean |SHAP| feature importance
      Local:  SHAP waterfall / force plots for individual predictions
```

---

## Models Compared

| Model | Rationale |
|---|---|
| **Logistic Regression** | Interpretable linear baseline; well-calibrated probabilities; fast to train |
| **Decision Tree** | Fully interpretable; reveals raw feature splits; prone to overfitting without pruning |
| **Random Forest** | Ensemble of decorrelated trees; robust to noise; strong out-of-box performance |
| **Extra Trees** | Greater randomisation than RF; lower variance; faster training |
| **Gradient Boosting** | Sequential boosting; high accuracy on tabular data; sensitive to hyperparameters |
| **HistGradientBoosting** | Scikit-learn's efficient histogram-based GBDT; handles missing values natively; preferred for larger datasets |
| **XGBoost** *(optional)* | Industry-standard GBDT; additional regularisation terms; excellent benchmark reference |

All models are wrapped in the same `sklearn.pipeline.Pipeline` to prevent data leakage — preprocessing is fit only on training folds.

---

## Evaluation Metrics

| Metric | Formula | When it matters |
|---|---|---|
| **Accuracy** | (TP + TN) / N | Useful only when classes are balanced; misleading otherwise |
| **Precision** | TP / (TP + FP) | Critical when false positives are costly (e.g., flagging a healthy patient as at-risk) |
| **Recall (Sensitivity)** | TP / (TP + FN) | Critical when false negatives are costly (e.g., missing a survivor who needed rescue) |
| **F1-score** | 2 × (P × R) / (P + R) | Balanced metric for imbalanced classes; combines precision and recall |
| **ROC AUC** | Area under the ROC curve | Primary model-selection metric; threshold-independent measure of separability |

**Primary selection criterion:** ROC AUC under stratified 5-fold cross-validation.  
**Secondary criterion:** F1-score on the positive class (survived = 1), tuned via threshold selection.

---

## Visualizations

The following plots are produced by `src/plots.py` and saved to `results/`:

| Plot | Purpose |
|---|---|
| Survival rate by `pclass` | Reveals socioeconomic stratification in survival |
| Survival rate by `sex` | Quantifies the "women and children first" effect |
| Age distribution by survival | Identifies age-related survival patterns |
| Fare distribution (log scale) | Shows ticket price as a socioeconomic proxy |
| Missing-value heatmap | Guides imputation strategy |
| Correlation matrix | Detects multicollinearity among numerical features |
| Engineered feature distributions | Validates `title`, `deck`, `family_size`, `is_alone` |
| Cross-validation score boxplots | Compares model stability across folds |
| ROC curves (all models) | Overlaid AUC comparison |
| Precision–Recall curve | Threshold selection for the tuned model |
| Confusion matrix (final model) | Breakdown of TP / TN / FP / FN on the test set |
| Calibration curve | Assesses probability reliability |
| SHAP summary plot | Global feature importance ranked by mean \|SHAP\| |
| SHAP beeswarm plot | Feature value direction and magnitude across all predictions |
| SHAP waterfall / force plot | Local explanation for individual predictions |

---

## Results

> Results will be populated after training is complete.

| Model | CV AUC (mean ± std) | Test Accuracy | Test F1 | Test AUC |
|---|---|---|---|---|
| Logistic Regression | — | — | — | — |
| Decision Tree | — | — | — | — |
| Random Forest | — | — | — | — |
| Extra Trees | — | — | — | — |
| Gradient Boosting | — | — | — | — |
| HistGradientBoosting | — | — | — | — |
| XGBoost | — | — | — | — |
| **Best Tuned Model** | — | — | — | — |

*Confusion matrix, ROC curve, and SHAP plots for the final model are saved in `results/`.*

---

## Key Takeaways

> To be updated upon project completion.

- **[Placeholder]** Which features proved most predictive, and how do they align with historical accounts?
- **[Placeholder]** Did ensemble methods outperform logistic regression, and by how much?
- **[Placeholder]** What threshold maximised F1, and what does that imply about the cost trade-off?
- **[Placeholder]** Which passenger profiles were most and least accurately classified?
- **[Placeholder]** What do SHAP values reveal about model reasoning vs. domain intuition?

---

## Future Improvements

1. **Stacking ensemble** — Combine the top 3 models using a meta-learner (e.g., logistic regression) to further reduce variance.
2. **Cabin feature recovery** — Apply NLP-based string matching or probabilistic imputation to recover more information from the heavily missing `cabin` column.
3. **Name-based feature engineering** — Extract family group survival rates using shared surnames (family survival encoding).
4. **Ticket prefix engineering** — Parse ticket number prefixes as additional socioeconomic signals.
5. **Probability calibration** — Apply Platt scaling or isotonic regression to improve the reliability of predicted probabilities for downstream decision systems.
6. **Automated feature selection** — Use RFECV or SHAP-based feature pruning to identify the minimal high-signal feature set.
7. **Optuna hyperparameter optimisation** — Replace `RandomizedSearchCV` with Optuna for more efficient Bayesian search over larger hyperparameter spaces.
8. **Fairness audit** — Measure and report performance disparities across demographic subgroups (sex, pclass) using fairness metrics.
9. **MLflow experiment tracking** — Log all runs, parameters, and metrics to MLflow for reproducibility and audit trail.
10. **Containerised reproducibility** — Package the full pipeline in a Docker container with a pinned `requirements.txt` to guarantee bit-for-bit reproducibility.

---

## Technologies

| Tool | Role |
|---|---|
| **Python 3.10+** | Core language |
| **pandas** | Data loading, wrangling, and feature engineering |
| **NumPy** | Numerical operations and array manipulation |
| **Matplotlib** | Low-level plotting and figure customisation |
| **Seaborn** | Statistical visualisation (distributions, heatmaps) |
| **scikit-learn** | Pipelines, preprocessing, cross-validation, all baseline models |
| **SHAP** | Model explainability — global and local feature attribution |
| **XGBoost** *(optional)* | Gradient-boosted trees benchmark |
| **Jupyter** | Interactive development and narrative notebooks |

---

## About This Project

This project was built as a portfolio piece demonstrating end-to-end machine learning competency on structured tabular data. The emphasis is on **process rigour** — proper train/test isolation, no data leakage, metric-appropriate model selection, and explainable predictions — rather than chasing benchmark leaderboard scores.

The Titanic dataset is deliberately simple enough to understand completely, yet rich enough to exercise the full ML workflow: missing data, class imbalance, mixed feature types, and the need to communicate probabilistic predictions to non-technical stakeholders.

**Skills demonstrated:** Data cleaning · Feature engineering · Sklearn pipelines · Model comparison · Hyperparameter tuning · Threshold optimisation · SHAP explainability · Technical writing

<!-- https://www.kaggle.com/datasets/vinicius150987/titanic3 -->