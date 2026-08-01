"""
utils.py
--------
Reusable helper utilities for binary classification projects.

Covers data I/O, train/test splitting, model persistence, evaluation,
cross-validation summaries, and reproducibility helpers.
All file paths are handled via :mod:`pathlib`; models are serialised with
:mod:`joblib`.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

PathLike = Union[str, Path]
Estimator = Union[BaseEstimator, Pipeline]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_random_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and the OS environment variable.

    Does *not* set framework-specific seeds (e.g. TensorFlow, PyTorch) to
    keep this module dependency-free.

    Parameters
    ----------
    seed:
        Integer seed value.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------

def load_data(
    path: PathLike,
    *,
    index_col: Optional[Union[int, str]] = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Parameters
    ----------
    path:
        Path to the CSV file.
    index_col:
        Column to use as the row index; ``None`` (default) uses the default
        integer index.
    **read_kwargs:
        Additional keyword arguments forwarded to :func:`pandas.read_csv`.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    ValueError
        If the loaded DataFrame is empty.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path, index_col=index_col, **read_kwargs)

    if df.empty:
        raise ValueError(f"Loaded DataFrame is empty: {path}")

    return df


def save_dataframe(
    df: pd.DataFrame,
    path: PathLike,
    *,
    index: bool = False,
    **to_csv_kwargs: Any,
) -> Path:
    """Save a DataFrame to CSV, creating parent directories if needed.

    Parameters
    ----------
    df:
        DataFrame to persist.
    path:
        Destination file path.
    index:
        Whether to write the row index; defaults to ``False``.
    **to_csv_kwargs:
        Additional keyword arguments forwarded to :meth:`~pd.DataFrame.to_csv`.

    Returns
    -------
    Path
        Resolved path of the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, **to_csv_kwargs)
    return path.resolve()


def load_dataframe(
    path: PathLike,
    *,
    index_col: Optional[Union[int, str]] = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    """Load a previously saved DataFrame from CSV.

    Thin wrapper around :func:`load_data`; provided as a symmetric
    counterpart to :func:`save_dataframe`.

    Parameters
    ----------
    path:
        Path to the CSV file.
    index_col:
        Column to restore as the row index.
    **read_kwargs:
        Additional keyword arguments forwarded to :func:`pandas.read_csv`.

    Returns
    -------
    pd.DataFrame
    """
    return load_data(path, index_col=index_col, **read_kwargs)


# ---------------------------------------------------------------------------
# Feature / target splitting
# ---------------------------------------------------------------------------

def split_features_target(
    df: pd.DataFrame,
    target: str,
    drop_columns: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate a DataFrame into a feature matrix and a target Series.

    Parameters
    ----------
    df:
        Full DataFrame including the target column.
    target:
        Name of the target column.
    drop_columns:
        Additional columns to discard before returning ``X`` (e.g. ID fields,
        free-text columns not used as features).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with ``target`` and any ``drop_columns`` removed.
    y : pd.Series
        Target Series.

    Raises
    ------
    KeyError
        If ``target`` is not present in ``df``.
    ValueError
        If any column in ``drop_columns`` is not present in ``df``.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in DataFrame.")

    drop_columns = drop_columns or []
    missing = [c for c in drop_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")

    y = df[target].copy()
    X = df.drop(columns=[target, *drop_columns])
    return X, y


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_model(
    model: Estimator,
    path: PathLike,
    *,
    compress: int = 3,
) -> Path:
    """Serialise a fitted estimator or pipeline to disk using joblib.

    Parameters
    ----------
    model:
        Fitted scikit-learn estimator or pipeline.
    path:
        Destination file path (conventionally ``*.joblib``).
    compress:
        Compression level 0–9; higher = smaller file, slower I/O.

    Returns
    -------
    Path
        Resolved path of the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=compress)
    return path.resolve()


def load_model(path: PathLike) -> Estimator:
    """Deserialise a joblib-serialised estimator or pipeline from disk.

    Parameters
    ----------
    path:
        Path to the ``.joblib`` file.

    Returns
    -------
    Estimator

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_classifier(
    model: Estimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    threshold: float = 0.5,
    pos_label: int = 1,
) -> dict[str, float]:
    """Compute key classification metrics on a held-out set.

    Parameters
    ----------
    model:
        Fitted estimator that implements ``predict`` and ``predict_proba``.
    X:
        Feature matrix.
    y:
        True labels.
    threshold:
        Decision threshold applied to ``predict_proba`` probabilities.
        Defaults to ``0.5``.
    pos_label:
        The positive class label used for precision, recall, and F1.

    Returns
    -------
    dict[str, float]
        Keys: ``accuracy``, ``precision``, ``recall``, ``f1``, ``roc_auc``.

    Raises
    ------
    ValueError
        If ``threshold`` is not in the open interval (0, 1).
    AttributeError
        If the model does not implement ``predict_proba``.
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")

    proba = model.predict_proba(X)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, pos_label=pos_label, zero_division=0),
        "recall": recall_score(y, y_pred, pos_label=pos_label, zero_division=0),
        "f1": f1_score(y, y_pred, pos_label=pos_label, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


def print_classification_metrics(
    model: Estimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    threshold: float = 0.5,
    target_names: Optional[list[str]] = None,
    title: str = "Classification Report",
) -> None:
    """Print a formatted evaluation summary to stdout.

    Displays the scalar metrics table from :func:`evaluate_classifier` plus
    scikit-learn's full :func:`~sklearn.metrics.classification_report`.

    Parameters
    ----------
    model:
        Fitted estimator.
    X:
        Feature matrix.
    y:
        True labels.
    threshold:
        Decision threshold; forwarded to :func:`evaluate_classifier`.
    target_names:
        Human-readable class names for the classification report (e.g.
        ``["Did not survive", "Survived"]``).
    title:
        Header string printed above the report.
    """
    proba = model.predict_proba(X)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    metrics = evaluate_classifier(model, X, y, threshold=threshold)

    width = 42
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"  Threshold: {threshold:.2f}")
    print(f"{'=' * width}")
    for name, value in metrics.items():
        print(f"  {name:<12} {value:.4f}")
    print(f"{'-' * width}")
    print(classification_report(y, y_pred, target_names=target_names, zero_division=0))


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cross_validation_summary(
    model: Estimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cv: int = 5,
    scoring: Union[str, list[str]] = "roc_auc",
    random_state: int = 42,
    return_train_score: bool = False,
) -> pd.DataFrame:
    """Run stratified k-fold cross-validation and return a tidy summary.

    Parameters
    ----------
    model:
        Unfitted (or cloneable) estimator or pipeline.
    X:
        Full feature matrix (before any train/test split).
    y:
        Full target Series.
    cv:
        Number of stratified folds.
    scoring:
        Metric name or list of metric names accepted by
        :func:`~sklearn.model_selection.cross_validate`.
    random_state:
        Seed for the :class:`~sklearn.model_selection.StratifiedKFold`
        splitter to ensure reproducibility.
    return_train_score:
        When ``True``, include training scores in the output.

    Returns
    -------
    pd.DataFrame
        One row per metric with columns ``mean``, ``std``, ``min``, ``max``.

    Raises
    ------
    ValueError
        If ``cv`` is less than 2.
    """
    if cv < 2:
        raise ValueError(f"cv must be >= 2, got {cv}")

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    if isinstance(scoring, str):
        scoring = [scoring]

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=skf,
        scoring=scoring,
        return_train_score=return_train_score,
        n_jobs=-1,
    )

    rows: list[dict[str, Any]] = []
    prefix = "test_"
    for metric in scoring:
        scores = cv_results[f"{prefix}{metric}"]
        rows.append(
            {
                "metric": metric,
                "mean": scores.mean(),
                "std": scores.std(),
                "min": scores.min(),
                "max": scores.max(),
            }
        )

    return pd.DataFrame(rows).set_index("metric")
