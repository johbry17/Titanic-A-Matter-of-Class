# Titanic — A Matter of Class
### End-to-End Binary Classification | Survival Prediction

![Status](https://img.shields.io/badge/status-in_review-teal)

🔗 [Read the full report](https://johbry17.github.io/Titanic-A-Matter-of-Class/)

The Vanderbilt dataset contains 1,309 Titanic passenger records, of which 500 are recorded as survivors. But survival was not evenly distributed. Women in first class survived at 97 percent. Men in third class at 15 percent.

This project works through the full binary classification workflow on the Titanic survival dataset: exploratory analysis, feature engineering, model comparison, hyperparameter tuning, and SHAP interpretation. A tuned Random Forest achieves a test ROC AUC of **0.904** and test accuracy of **0.847** on 262 held-out passengers.

## Contents

- [Published Report](#published-report)
- [Results](#results)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Methodology](#methodology)
- [Reproducing the Work](#reproducing-the-work)
- [Limitations](#limitations)
- [Technologies](#technologies)
- [License](#license)
- [Author](#author)

---

## Published Report

**[johbry17.github.io/Titanic-A-Matter-of-Class](https://johbry17.github.io/Titanic-A-Matter-of-Class/)**

The Quarto report is the principal publication. For the full technical walkthrough:

- [EDA Notebook](https://johbry17.github.io/Titanic-A-Matter-of-Class/notebooks/01_eda.html) — Dataset audit, distributions, survival analysis, feature engineering
- [Modeling Notebook](https://johbry17.github.io/Titanic-A-Matter-of-Class/notebooks/02_modeling.html) — Pipeline, CV benchmark, tuning, threshold analysis, SHAP

---

## Results

| Model | CV AUC (mean ± std) | Test AUC | Test Accuracy | Test F1 |
|---|---|---|---|---|
| **Random Forest (tuned)** | **0.858 ± 0.017** | **0.904** | **0.847** | **0.794** |
| Gradient Boosting | 0.855 ± 0.009 | — | — | — |
| XGBoost | 0.855 ± 0.011 | — | — | — |
| Extra Trees | 0.850 ± 0.019 | — | — | — |
| Logistic Regression (baseline) | 0.848 ± 0.010 | — | — | — |
| HistGradientBoosting | 0.841 ± 0.006 | — | — | — |
| Decision Tree | 0.827 ± 0.010 | — | — | — |

**Key findings:**

- **Sex** was the strongest predictor. Female passengers survived at ~74% vs ~19% for males.
- **Passenger class** formed the second axis: 1st class 63%, 2nd 47%, 3rd 24%.
- **Engineered features** (`title`, `has_cabin`, `deck`, `family_size`) improved on raw features throughout.
- **Family size** showed a non-linear effect: solo travelers and very large families fared worst; families of 2–4 fared best.
- **SHAP values** confirm sex, title, and fare as the dominant global contributors, with deck location and family structure adding meaningful signal.
- Hyperparameter tuning produced a marginal +0.0008 AUC gain. The optimal decision threshold (0.50) is the default.

---

## Dataset

| Property | Detail |
|---|---|
| **Source** | [Vanderbilt Biostatistics](http://biostat.mc.vanderbilt.edu/DataSets) / [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) |
| **File** | `data/titanic3.csv` |
| **Observations** | 1,309 passengers |
| **Target** | `survived` — 1 = Survived, 0 = Did not survive |
| **Class balance** | ~38% positive (survived) |

---

## Repository Structure

```
titanic-a-matter-of-class/
│
├── data/
│   └── titanic3.csv             # Source dataset (do not modify)
│
├── docs/                        # Rendered Quarto site (GitHub Pages)
│   ├── index.html               # Quarto publication
│   └── notebooks/
│       ├── 01_eda.html          # Rendered EDA notebook
│       └── 02_modeling.html     # Rendered modeling notebook
│
├── models/
│   └── titanic_random_forest_tuned.joblib  # Serialised final model
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   └── 02_modeling.ipynb        # Full modelling pipeline
│
├── results/                     # Exported figures
│
├── scripts/
│   ├── convert_notebooks.py     # nbconvert → themed HTML
│   └── site.js                  # Copyright year + back-to-top
│
├── src/                         # Reusable Python modules
│   ├── pipeline.py              # ColumnTransformer + Pipeline factory
│   ├── models.py                # Classifier definitions
│   ├── plots.py                 # Plotting helpers
│   └── utils.py                 # CV, metrics, model persistence, I/O
│
├── css/
│   ├── observatory-light.scss   # Quarto site theme
│   ├── _base.scss               # Shared theme components
│   └── notebook-theme.css       # nbconvert HTML theme
│
├── index.qmd                    # Quarto report source
├── _quarto.yml                  # Quarto configuration
├── requirements.txt             # Python dependencies
├── portfolio-page.md            # Portfolio page (for external migration)
└── README.md
```

---

## Methodology

```
Raw Data
   │
   ▼
Exploratory Data Analysis
   │  Distributions, survival rates by feature, missing-value audit,
   │  correlation analysis, outlier inspection
   │
   ▼
Feature Engineering
   │  title (from name), deck (from cabin), family_size, is_alone,
   │  has_cabin, ticket_group_size; leakage columns excluded
   │
   ▼
Train / Test Split
   │  80/20 stratified split; test set sealed for final evaluation only
   │
   ▼
Cross-Validation Benchmark
   │  Stratified 5-fold CV on 7 candidate models;
   │  ROC AUC as primary selection criterion
   │
   ▼
Hyperparameter Tuning
   │  RandomizedSearchCV (50 iterations) on the best model
   │
   ▼
Test-Set Evaluation
   │  Confusion matrix, ROC curve, Precision-Recall curve,
   │  threshold analysis, classification report
   │
   ▼
Interpretation
      SHAP summary (global) and waterfall plots (individual predictions)
```

---

## Reproducing the Work

**Requirements:** Python 3.10+, conda (recommended), [Quarto](https://quarto.org/) for rendering the report.

```bash
# Clone the repository
git clone https://github.com/johbry17/Titanic-A-Matter-of-Class.git
cd Titanic-A-Matter-of-Class

# Create environment and install dependencies
conda create -n dev python=3.10
conda activate dev
pip install -r requirements.txt

# Run the notebooks (in order)
jupyter lab notebooks/01_eda.ipynb
jupyter lab notebooks/02_modeling.ipynb

# Convert notebooks to HTML (from project root)
python scripts/convert_notebooks.py

# Render the Quarto publication
quarto render
```

The serialised model (`models/titanic_random_forest_tuned.joblib`) is included for downstream use without retraining.

---

## Limitations

- The dataset covers passengers only, not crew.
- `age` is ~20% missing; `cabin` is ~77% missing. Both are imputed inside the pipeline.
- `ticket_group_size` is computed from the full dataset before splitting, introducing mild data leakage. The practical impact is small but noted.
- The model identifies statistical patterns; it cannot account for factors unmeasured in the data (deck location at time of impact, awareness of the sinking, lifeboat proximity).

---

## Technologies

| Tool | Role |
|---|---|
| **Python 3.10+** | Core language |
| **pandas / NumPy** | Data manipulation and feature engineering |
| **scikit-learn** | Pipelines, preprocessing, CV, all models |
| **XGBoost** | Additional GBDT benchmark |
| **SHAP** | Model interpretability |
| **Matplotlib / seaborn** | Visualization |
| **Jupyter** | Interactive development |
| **Quarto** | Report and site publication |
| **nbconvert** | Notebook → standalone HTML |

---

## License

Data obtained from Vanderbilt University Department of Biostatistics, courtesy of the department.

Original written content, documentation, and visualizations are licensed under [CC BY 4.0](LICENSE.md). Source code is licensed separately under the [MIT License](LICENSE-CODE.md).

Third-party data and materials are subject to their respective licenses and terms of use.

## Author

**Bryan Johns** · January 2027  
[bryan.johns@informedwanderer.com](mailto:bryan.johns@informedwanderer.com) | [LinkedIn](https://www.linkedin.com/in/b-johns/) | [GitHub](https://github.com/johbry17) | [Portfolio](https://informedwanderer.com)  
— Fluent in Data. Fluent in Human.

<!-- Data source: http://biostat.mc.vanderbilt.edu/DataSets — titanic3 -->
<!-- Kaggle: https://www.kaggle.com/competitions/titanic -->
