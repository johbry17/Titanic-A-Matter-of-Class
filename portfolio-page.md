# Titanic: A Matter of Class

**Can a machine predict who survived the night the Titanic sank?**

The answer turns out to be yes — with 85 percent accuracy and an ROC AUC of 0.90 — and what the model learns is as interesting as how well it performs.

---

## Links

| | |
|---|---|
| **Published report** | [johbry17.github.io/Titanic-A-Matter-of-Class](https://johbry17.github.io/Titanic-A-Matter-of-Class/) |
| **EDA notebook** | [01_eda.html](https://johbry17.github.io/Titanic-A-Matter-of-Class/notebooks/01_eda.html) |
| **Modeling notebook** | [02_modeling.html](https://johbry17.github.io/Titanic-A-Matter-of-Class/notebooks/02_modeling.html) |
| **GitHub repository** | [github.com/johbry17/Titanic-A-Matter-of-Class](https://github.com/johbry17/Titanic-A-Matter-of-Class) |

---

## Project Overview

The Titanic survival dataset is one of machine learning's most familiar benchmarks — which makes it easy to underestimate. At 1,309 passengers with a known binary outcome, it's small enough to understand completely and rich enough to exercise real analytical decisions: missing data at different rates and severities, mixed feature types, class imbalance, and interactions that raw features don't expose.

The exploratory analysis begins by auditing what's actually in the data: two columns (`boat` and `body`) record post-event information and have to be excluded entirely before any modeling — a leakage trap that's easy to miss. The cabin column is 77% missing, which sounds like useless noise until you notice that *having a recorded cabin number* is itself predictive. Upper-deck passengers had better lifeboat access; whether the record exists is a signal about where they were on the ship.

Seven classifiers are benchmarked under identical stratified 5-fold cross-validation. The top five span only 0.012 AUC, which reveals something true about the problem: the core survival signal (sex × class × fare) is largely linear, and Logistic Regression competes closely with every ensemble method. The tuned Random Forest wins with CV AUC of 0.858 and achieves a test ROC AUC of **0.904** — but the competitive performance of simpler models is itself a finding worth noting.

SHAP interpretation confirms what the EDA suggested: sex is the dominant predictor by a wide margin, consistent with the historical record. Title (extracted from passenger names) adds precision over raw sex by encoding social rank — `Mrs` and `Miss` above 70% survival, `Mr` below 20%. Family size introduces a non-linear pattern that the linear baseline misses: solo travelers and very large families fared worst; small family groups of two to four fared best.

The full workflow — pipeline construction, CV benchmark, hyperparameter tuning, threshold analysis, and global and local SHAP explanations — is documented in the notebooks with the reasoning behind each decision.

---

## Gallery

### 1. `results/survival_sex_class.png`
*Survival rates by passenger class and sex — the central finding of the EDA.*
Recommend including because it communicates the essential story of the dataset at a glance: the intersection of sex and class explains most of the variation in survival, with a 97% / 15% spread from best to worst.

### 2. `results/shap_summary.png`
*SHAP beeswarm plot: global feature importance with direction and magnitude across all 262 test passengers.*
Recommend including because it shows what the model actually learned — sex and engineered features dominate, and the direction of each feature's effect is immediately readable.

### 3. `results/cv_comparison_boxplot.png`
*CV ROC AUC distributions across all seven models, 5 folds each.*
Recommend including because it makes the model comparison concrete and shows variance alongside mean performance — a tightly-grouped set of competitive models with no clear outlier at the top.

### 4. `results/confusion_matrix.png`
*Confusion matrix for the final model on the test set (262 passengers).*
Recommend including because it communicates real prediction behavior: 85% accuracy, with more misses on survivors (false negatives) than false alarms.

### 5. `results/shap_waterfall_survivor.png` and `results/shap_waterfall_non_survivor.png`
*SHAP waterfall plots for a high-confidence predicted survivor (p=0.998) and a high-confidence predicted non-survivor (p=0.039).*
Recommend including as a pair to show local explainability: the model's reasoning for individual passengers is specific, directional, and interpretable.

---

## References

**Primary dataset:**
Haber, M. (n.d.). *Titanic3*. Vanderbilt Biostatistics. <http://biostat.mc.vanderbilt.edu/DataSets>

Also available via Kaggle: [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)

**Key libraries:**
- [scikit-learn](https://scikit-learn.org/) — Pipelines, preprocessing, cross-validation, model selection
- [XGBoost](https://xgboost.readthedocs.io/) — Gradient boosted trees
- [SHAP](https://shap.readthedocs.io/) — Shapley value model interpretation
- [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/) — Data manipulation and visualization
- [Quarto](https://quarto.org/) — Report and site publishing
