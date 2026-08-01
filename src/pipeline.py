"""
pipeline.py
-----------
Reusable preprocessing pipeline factory for binary classification tasks.

Automatically infers numerical and categorical feature sets from a DataFrame,
builds a ColumnTransformer, and wraps it with any scikit-learn-compatible
estimator in a single Pipeline object.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Feature identification
# ---------------------------------------------------------------------------

def identify_numerical_features(
    df: pd.DataFrame,
    exclude: Optional[list[str]] = None,
) -> list[str]:
    """Return numerical column names, optionally excluding specified columns.

    Parameters
    ----------
    df:
        Input DataFrame (should not contain the target variable).
    exclude:
        Column names to omit from the returned list (e.g. target, ID columns).

    Returns
    -------
    list[str]
        Sorted list of numerical feature names.
    """
    exclude = set(exclude or [])
    return sorted(
        col for col in df.select_dtypes(include=["number"]).columns
        if col not in exclude
    )


def identify_categorical_features(
    df: pd.DataFrame,
    exclude: Optional[list[str]] = None,
    include_object: bool = True,
    include_category: bool = True,
) -> list[str]:
    """Return categorical column names, optionally excluding specified columns.

    Parameters
    ----------
    df:
        Input DataFrame (should not contain the target variable).
    exclude:
        Column names to omit from the returned list.
    include_object:
        Include ``object`` dtype columns (default ``True``).
    include_category:
        Include ``category`` dtype columns (default ``True``).

    Returns
    -------
    list[str]
        Sorted list of categorical feature names.
    """
    exclude = set(exclude or [])
    dtypes: list[str] = []
    if include_object:
        dtypes.append("object")
    if include_category:
        dtypes.append("category")

    return sorted(
        col for col in df.select_dtypes(include=dtypes).columns
        if col not in exclude
    )


# ---------------------------------------------------------------------------
# Sub-pipeline builders
# ---------------------------------------------------------------------------

def build_numerical_transformer(scale: bool = True) -> Pipeline:
    """Impute with median, then optionally standardise.

    Parameters
    ----------
    scale:
        When ``True`` (default), append a :class:`StandardScaler` step.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)


def build_categorical_transformer() -> Pipeline:
    """Impute with most-frequent value, then one-hot encode.

    Unknown categories seen at inference time are silently ignored.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# ColumnTransformer factory
# ---------------------------------------------------------------------------

def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
    scale_numerical: bool = True,
) -> ColumnTransformer:
    """Assemble a ColumnTransformer from feature lists.

    Columns not present in either list are dropped (``remainder="drop"``).

    Parameters
    ----------
    numerical_features:
        Column names to route through the numerical transformer.
    categorical_features:
        Column names to route through the categorical transformer.
    scale_numerical:
        Passed through to :func:`build_numerical_transformer`.

    Returns
    -------
    sklearn.compose.ColumnTransformer
    """
    transformers = []

    if numerical_features:
        transformers.append(
            (
                "numerical",
                build_numerical_transformer(scale=scale_numerical),
                numerical_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                build_categorical_transformer(),
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ---------------------------------------------------------------------------
# Full pipeline factory
# ---------------------------------------------------------------------------

def create_pipeline(
    model: BaseEstimator,
    df: pd.DataFrame,
    *,
    target: str,
    drop_columns: Optional[list[str]] = None,
    scale_numerical: bool = True,
) -> Pipeline:
    """Build a complete preprocessing + estimator Pipeline.

    Feature sets are inferred automatically from ``df`` after removing
    ``target`` and any columns listed in ``drop_columns``.

    Parameters
    ----------
    model:
        Any scikit-learn-compatible classifier (must implement ``fit`` /
        ``predict`` / ``predict_proba``).
    df:
        Training DataFrame used to infer feature types.  The target column
        must still be present so it can be excluded from the feature sets.
    target:
        Name of the target column (excluded from features automatically).
    drop_columns:
        Additional columns to drop before feature inference (e.g. IDs, free-
        text fields, columns with high cardinality that should be handled
        separately in feature engineering).
    scale_numerical:
        When ``True`` (default), numerical features are standardised.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted pipeline with steps ``["preprocessor", "model"]``.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> pipe = create_pipeline(
    ...     RandomForestClassifier(n_estimators=100, random_state=42),
    ...     df=X_train,          # feature columns only, or include target
    ...     target="survived",
    ...     drop_columns=["name", "ticket", "cabin", "boat", "body", "home.dest"],
    ... )
    >>> pipe.fit(X_train, y_train)
    """
    always_exclude = {target} | set(drop_columns or [])

    feature_df = df.drop(
        columns=[c for c in always_exclude if c in df.columns]
    )

    numerical_features = identify_numerical_features(feature_df)
    categorical_features = identify_categorical_features(feature_df)

    preprocessor = build_preprocessor(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        scale_numerical=scale_numerical,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


# ---------------------------------------------------------------------------
# Introspection helper
# ---------------------------------------------------------------------------

def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Return the feature names produced by the ColumnTransformer.

    Useful for inspecting transformed feature space (e.g. for SHAP).

    Parameters
    ----------
    pipeline:
        A fitted pipeline whose first step is named ``"preprocessor"`` and is
        a :class:`~sklearn.compose.ColumnTransformer`.

    Returns
    -------
    list[str]
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())
