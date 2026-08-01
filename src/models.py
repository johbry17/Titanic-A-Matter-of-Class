"""
models.py
---------
Initialised classifier definitions for the Titanic survival benchmark.

Each function returns a configured but *unfitted* estimator with sensible
defaults that are reasonable starting points before hyperparameter tuning.
XGBoost is included only when the ``xgboost`` package is available.
"""

from __future__ import annotations

import importlib
from typing import Optional

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Individual model factories
# ---------------------------------------------------------------------------

def logistic_regression(
    C: float = 1.0,
    max_iter: int = 1_000,
    random_state: int = 42,
) -> LogisticRegression:
    """Regularised logistic regression — interpretable linear baseline.

    Parameters
    ----------
    C:
        Inverse of regularisation strength; smaller values = stronger penalty.
    max_iter:
        Maximum iterations for the solver to converge.
    random_state:
        Random seed for reproducibility.
    """
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver="lbfgs",
        random_state=random_state,
    )


def decision_tree(
    max_depth: Optional[int] = 5,
    min_samples_leaf: int = 10,
    random_state: int = 42,
) -> DecisionTreeClassifier:
    """Single decision tree — fully interpretable; prone to overfitting when unconstrained.

    Parameters
    ----------
    max_depth:
        Maximum tree depth; ``None`` grows until leaves are pure.
    min_samples_leaf:
        Minimum samples required at a leaf node (light regularisation).
    random_state:
        Random seed for reproducibility.
    """
    return DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )


def random_forest(
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 4,
    max_features: str = "sqrt",
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Bagged ensemble of decorrelated trees — robust out-of-box performance.

    Parameters
    ----------
    n_estimators:
        Number of trees in the forest.
    max_depth:
        Maximum tree depth; ``None`` expands until leaves are pure.
    min_samples_leaf:
        Minimum samples at a leaf node.
    max_features:
        Number of features considered at each split (``"sqrt"`` is standard).
    random_state:
        Random seed for reproducibility.
    n_jobs:
        Number of parallel jobs; ``-1`` uses all available cores.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def extra_trees(
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 4,
    max_features: str = "sqrt",
    random_state: int = 42,
    n_jobs: int = -1,
) -> ExtraTreesClassifier:
    """Extremely randomised trees — greater randomisation than RF; lower variance.

    Parameters
    ----------
    n_estimators:
        Number of trees in the forest.
    max_depth:
        Maximum tree depth; ``None`` expands until leaves are pure.
    min_samples_leaf:
        Minimum samples at a leaf node.
    max_features:
        Number of features considered at each split.
    random_state:
        Random seed for reproducibility.
    n_jobs:
        Number of parallel jobs; ``-1`` uses all available cores.
    """
    return ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def gradient_boosting(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    min_samples_leaf: int = 10,
    subsample: float = 0.8,
    random_state: int = 42,
) -> GradientBoostingClassifier:
    """Sequential boosting — high accuracy on tabular data; slower to train.

    Parameters
    ----------
    n_estimators:
        Number of boosting stages.
    learning_rate:
        Shrinks each tree's contribution; lower values need more trees.
    max_depth:
        Maximum individual tree depth.
    min_samples_leaf:
        Minimum samples at a leaf node.
    subsample:
        Fraction of samples drawn per tree (stochastic gradient boosting).
    random_state:
        Random seed for reproducibility.
    """
    return GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        subsample=subsample,
        random_state=random_state,
    )


def hist_gradient_boosting(
    max_iter: int = 300,
    learning_rate: float = 0.05,
    max_depth: Optional[int] = 5,
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.1,
    random_state: int = 42,
) -> HistGradientBoostingClassifier:
    """Histogram-based GBDT — fast, handles missing values natively.

    Parameters
    ----------
    max_iter:
        Maximum number of boosting iterations.
    learning_rate:
        Shrinks each tree's contribution.
    max_depth:
        Maximum tree depth; ``None`` is unconstrained.
    min_samples_leaf:
        Minimum samples at a leaf node (primary regularisation knob).
    l2_regularization:
        L2 regularisation term applied to leaf values.
    random_state:
        Random seed for reproducibility.
    """
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        random_state=random_state,
    )


def xgboost_classifier(
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.1,
    reg_lambda: float = 1.0,
    use_label_encoder: bool = False,
    eval_metric: str = "logloss",
    random_state: int = 42,
    n_jobs: int = -1,
) -> BaseEstimator:
    """XGBoost gradient-boosted trees — industry-standard benchmark.

    Raises
    ------
    ImportError
        If the ``xgboost`` package is not installed.

    Parameters
    ----------
    n_estimators:
        Number of boosting rounds.
    learning_rate:
        Step size shrinkage.
    max_depth:
        Maximum tree depth.
    subsample:
        Row subsampling ratio per tree.
    colsample_bytree:
        Feature subsampling ratio per tree.
    reg_alpha:
        L1 regularisation on leaf weights.
    reg_lambda:
        L2 regularisation on leaf weights.
    use_label_encoder:
        Deprecated XGBoost flag; set ``False`` to silence warnings.
    eval_metric:
        Metric used for early stopping evaluation (when a validation set is passed).
    random_state:
        Random seed for reproducibility.
    n_jobs:
        Number of parallel jobs; ``-1`` uses all available cores.
    """
    xgb = importlib.import_module("xgboost")
    return xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        use_label_encoder=use_label_encoder,
        eval_metric=eval_metric,
        random_state=random_state,
        n_jobs=n_jobs,
    )


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

def get_all_models(include_xgboost: bool = True) -> dict[str, BaseEstimator]:
    """Return a dictionary of initialised, unfitted classifiers.

    Parameters
    ----------
    include_xgboost:
        When ``True`` (default), attempt to include XGBoost.  If the package
        is not installed the entry is silently omitted rather than raising.

    Returns
    -------
    dict[str, BaseEstimator]
        Keys are human-readable model names; values are unfitted estimators.

    Examples
    --------
    >>> from src.models import get_all_models
    >>> models = get_all_models()
    >>> for name, clf in models.items():
    ...     print(name, clf)
    """
    models: dict[str, BaseEstimator] = {
        "Logistic Regression": logistic_regression(),
        "Decision Tree": decision_tree(),
        "Random Forest": random_forest(),
        "Extra Trees": extra_trees(),
        "Gradient Boosting": gradient_boosting(),
        "HistGradientBoosting": hist_gradient_boosting(),
    }

    if include_xgboost:
        try:
            models["XGBoost"] = xgboost_classifier()
        except ImportError:
            pass  # xgboost not installed; entry omitted

    return models
