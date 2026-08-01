"""
plots.py
--------
Reusable plotting library for binary classification projects.

Every public function accepts an optional ``ax`` parameter (use an existing
Axes or ``None`` to create a new one) and returns ``(Figure, Axes)``.
Pass a ``path`` argument to any function to save the figure automatically.

Requires: matplotlib, seaborn, scikit-learn.
Optional: shap (for :func:`plot_shap_summary`).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

PathLike = Union[str, Path]
ArrayLike = Union[np.ndarray, pd.Series, list]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _resolve_ax(
    ax: Optional[Axes],
    figsize: tuple[float, float],
) -> tuple[Figure, Axes]:
    """Return (fig, ax), creating a new figure only when ax is None."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    return fig, ax  # type: ignore[return-value]


def _style_ax(
    ax: Axes,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
) -> None:
    """Apply consistent title and axis labels to an Axes."""
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(labelsize=10)


def _maybe_save(fig: Figure, path: Optional[PathLike]) -> None:
    """Save figure to *path* when provided, creating parent dirs as needed."""
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight", dpi=150)


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------

def plot_missing_values(
    df: pd.DataFrame,
    *,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (10, 5),
    title: str = "Missing Values per Column",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Bar chart of missing-value counts and percentages per column.

    Only columns with at least one missing value are shown.

    Parameters
    ----------
    df:
        Input DataFrame to audit.
    ax:
        Existing Axes to draw on; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    path:
        Optional file path; the figure is saved here when provided.

    Returns
    -------
    tuple[Figure, Axes]
    """
    missing = (
        df.isnull()
        .sum()
        .rename("count")
        .to_frame()
        .assign(pct=lambda d: d["count"] / len(df) * 100)
        .query("count > 0")
        .sort_values("count", ascending=False)
    )

    if missing.empty:
        fig, ax = _resolve_ax(ax, figsize)
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center",
                transform=ax.transAxes, fontsize=13)
        _style_ax(ax, title)
        _maybe_save(fig, path)
        return fig, ax

    fig, ax = _resolve_ax(ax, figsize)
    bars = ax.bar(missing.index, missing["count"], color=sns.color_palette("muted")[0])

    for bar, (_, row) in zip(bars, missing.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{row['pct']:.1f}%",
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_xticklabels(missing.index, rotation=45, ha="right")
    _style_ax(ax, title, ylabel="Missing count")
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_target_distribution(
    y: ArrayLike,
    *,
    class_names: Optional[list[str]] = None,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (6, 4),
    title: str = "Target Distribution",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Bar chart showing class counts and percentages.

    Parameters
    ----------
    y:
        Target array or Series.
    class_names:
        Human-readable labels for each class value; order must match
        ``sorted(unique(y))``.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    s = pd.Series(y)
    counts = s.value_counts().sort_index()
    labels = class_names if class_names else [str(c) for c in counts.index]

    fig, ax = _resolve_ax(ax, figsize)
    bars = ax.bar(labels, counts.values, color=sns.color_palette("muted")[:len(labels)])

    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.005,
            f"{count}\n({count / total * 100:.1f}%)",
            ha="center", va="bottom", fontsize=10,
        )

    _style_ax(ax, title, ylabel="Count")
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_survival_rates(
    df: pd.DataFrame,
    feature: str,
    target: str,
    *,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (7, 4),
    title: Optional[str] = None,
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Grouped bar chart of positive-class rate per category of *feature*.

    Parameters
    ----------
    df:
        DataFrame containing both *feature* and *target* columns.
    feature:
        Name of the grouping column (categorical or low-cardinality numerical).
    target:
        Name of the binary target column (0 / 1).
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title; defaults to ``"<target> Rate by <feature>"``.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    rates = df.groupby(feature)[target].mean().sort_values(ascending=False)
    counts = df.groupby(feature)[target].count()

    fig, ax = _resolve_ax(ax, figsize)
    bars = ax.bar(
        [str(v) for v in rates.index],
        rates.values,
        color=sns.color_palette("muted")[:len(rates)],
    )

    for bar, (cat, rate) in zip(bars, rates.items()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{rate:.0%}\n(n={counts[cat]})",
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_ylim(0, min(rates.max() + 0.2, 1.05))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xticklabels([str(v) for v in rates.index], rotation=30, ha="right")

    _style_ax(
        ax,
        title or f"{target} Rate by {feature}",
        xlabel=feature,
        ylabel=f"{target} rate",
    )
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    class_names: Optional[list[str]] = None,
    normalise: bool = False,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (5, 4),
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Heatmap confusion matrix with optional row-normalisation.

    Parameters
    ----------
    y_true:
        Ground-truth labels.
    y_pred:
        Predicted labels.
    class_names:
        Display names for classes; order must match sorted unique labels.
    normalise:
        When ``True``, show proportions instead of raw counts.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    cmap:
        Matplotlib colourmap name.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    normalize = "true" if normalise else None
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    fmt = ".2f" if normalise else "d"

    fig, ax = _resolve_ax(ax, figsize)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap=cmap, values_format=fmt)
    _style_ax(ax, title)
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_roc_curve(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    *,
    label: Optional[str] = None,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (6, 5),
    title: str = "ROC Curve",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Receiver operating characteristic curve with AUC annotation.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_proba:
        Predicted probabilities for the positive class.
    label:
        Legend label; defaults to ``"AUC = <score>"``.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    curve_label = label or f"AUC = {roc_auc:.3f}"

    fig, ax = _resolve_ax(ax, figsize)
    ax.plot(fpr, tpr, lw=2, label=curve_label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", lw=1, label="Random")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.legend(fontsize=10)
    _style_ax(ax, title, xlabel="False Positive Rate", ylabel="True Positive Rate")
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_precision_recall_curve(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    *,
    label: Optional[str] = None,
    threshold_marker: Optional[float] = None,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (6, 5),
    title: str = "Precision–Recall Curve",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Precision–Recall curve with average-precision annotation.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_proba:
        Predicted probabilities for the positive class.
    label:
        Legend label; defaults to ``"AP = <score>"``.
    threshold_marker:
        When provided, a marker is drawn at the point on the curve closest to
        this probability threshold.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    curve_label = label or f"AP = {ap:.3f}"

    fig, ax = _resolve_ax(ax, figsize)
    ax.plot(recall, precision, lw=2, label=curve_label)

    if threshold_marker is not None and len(thresholds) > 0:
        idx = int(np.argmin(np.abs(thresholds - threshold_marker)))
        ax.scatter(
            recall[idx], precision[idx],
            s=80, zorder=5,
            label=f"Threshold = {threshold_marker:.2f}",
        )

    # Baseline: prevalence
    baseline = np.mean(np.asarray(y_true))
    ax.axhline(baseline, linestyle="--", color="grey", lw=1,
               label=f"Baseline (prev = {baseline:.2f})")

    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.legend(fontsize=10)
    _style_ax(ax, title, xlabel="Recall", ylabel="Precision")
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_feature_importance(
    importances: ArrayLike,
    feature_names: Sequence[str],
    *,
    top_n: int = 20,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (8, 6),
    title: str = "Feature Importance",
    xlabel: str = "Importance",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Horizontal bar chart of feature importances, sorted descending.

    Compatible with any importance array: ``model.feature_importances_``,
    SHAP mean |values|, logistic regression coefficients, etc.

    Parameters
    ----------
    importances:
        1-D array of importance scores, one per feature.
    feature_names:
        Feature names corresponding to *importances*.
    top_n:
        Maximum number of features to display.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    xlabel:
        X-axis label (change to e.g. ``"Mean |SHAP value|"`` as needed).
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    imp = np.asarray(importances)
    names = np.asarray(feature_names)

    order = np.argsort(imp)[::-1][:top_n]
    imp_sorted = imp[order][::-1]
    names_sorted = names[order][::-1]

    fig, ax = _resolve_ax(ax, (figsize[0], max(figsize[1], top_n * 0.35)))
    ax.barh(names_sorted, imp_sorted, color=sns.color_palette("muted")[0])
    ax.axvline(0, color="black", linewidth=0.8)
    _style_ax(ax, title, xlabel=xlabel)
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_learning_curve(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    *,
    cv: int = 5,
    scoring: str = "roc_auc",
    train_sizes: ArrayLike = np.linspace(0.1, 1.0, 8),
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (8, 5),
    title: str = "Learning Curve",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Training vs. validation score across increasing training-set sizes.

    Useful for diagnosing bias/variance trade-off.

    Parameters
    ----------
    model:
        Unfitted scikit-learn estimator or pipeline.
    X:
        Feature matrix.
    y:
        Target array.
    cv:
        Number of stratified cross-validation folds.
    scoring:
        Scorer name accepted by :func:`~sklearn.model_selection.learning_curve`.
    train_sizes:
        Fractions or absolute sizes of training sets to evaluate.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        cv=skf,
        scoring=scoring,
        train_sizes=np.asarray(train_sizes),
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = _resolve_ax(ax, figsize)
    ax.plot(sizes, train_mean, "o-", label="Training score")
    ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
    ax.plot(sizes, val_mean, "o-", label="Validation score")
    ax.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)
    ax.legend(fontsize=10)
    _style_ax(ax, title, xlabel="Training set size", ylabel=scoring)
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_cv_results(
    cv_scores: dict[str, Sequence[float]],
    *,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (10, 5),
    title: str = "Cross-Validation Score Distribution",
    ylabel: str = "ROC AUC",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """Box plot comparing per-fold CV scores across multiple models.

    Parameters
    ----------
    cv_scores:
        Mapping of model name → sequence of per-fold scores.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    ylabel:
        Y-axis label (should match the metric name in *cv_scores*).
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]

    Examples
    --------
    >>> plot_cv_results({"RF": [0.83, 0.85, 0.84], "LR": [0.79, 0.80, 0.81]})
    """
    names = list(cv_scores.keys())
    data = [list(cv_scores[n]) for n in names]

    fig, ax = _resolve_ax(ax, figsize)
    bp = ax.boxplot(data, patch_artist=True, medianprops={"color": "black", "lw": 2})

    palette = sns.color_palette("muted", len(names))
    for patch, colour in zip(bp["boxes"], palette):
        patch.set_facecolor(colour)

    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=10)
    _style_ax(ax, title, ylabel=ylabel)
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_probability_distribution(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    *,
    threshold: float = 0.5,
    class_names: Optional[list[str]] = None,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (8, 5),
    title: str = "Predicted Probability Distribution",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """KDE curves of predicted probabilities, one per true class.

    A vertical line marks the decision threshold.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_proba:
        Predicted probabilities for the positive class.
    threshold:
        Decision threshold drawn as a vertical dashed line.
    class_names:
        Display names for classes ``[0, 1]``.
    ax:
        Existing Axes; ``None`` creates a new figure.
    figsize:
        Figure size when creating a new Axes.
    title:
        Plot title.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]
    """
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_proba)
    class_names = class_names or ["Class 0", "Class 1"]

    fig, ax = _resolve_ax(ax, figsize)
    for cls, name, colour in zip(
        [0, 1], class_names, sns.color_palette("muted")[:2]
    ):
        mask = y_arr == cls
        sns.kdeplot(p_arr[mask], ax=ax, fill=True, label=name, color=colour, alpha=0.4)

    ax.axvline(threshold, linestyle="--", color="red", lw=1.5,
               label=f"Threshold = {threshold:.2f}")
    ax.set_xlim([-0.02, 1.02])
    ax.legend(fontsize=10)
    _style_ax(ax, title, xlabel="Predicted probability", ylabel="Density")
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax


def plot_shap_summary(
    shap_values: Union[np.ndarray, list],
    X: pd.DataFrame,
    *,
    max_display: int = 20,
    plot_type: str = "dot",
    figsize: tuple[float, float] = (9, 7),
    title: str = "SHAP Summary",
    path: Optional[PathLike] = None,
) -> tuple[Figure, Axes]:
    """SHAP beeswarm / bar summary plot.

    Requires the ``shap`` package.

    Parameters
    ----------
    shap_values:
        SHAP value matrix — shape ``(n_samples, n_features)`` for binary
        classification.  Pass ``explainer.shap_values(X)[1]`` for tree-based
        models that return per-class arrays.
    X:
        Feature DataFrame used to compute SHAP values (provides feature names
        and value colours).
    max_display:
        Maximum number of features to display.
    plot_type:
        ``"dot"`` (beeswarm, default) or ``"bar"`` (mean |SHAP|).
    figsize:
        Figure size passed to matplotlib before SHAP renders.
    title:
        Title appended above the SHAP plot.
    path:
        Optional save path.

    Returns
    -------
    tuple[Figure, Axes]

    Raises
    ------
    ImportError
        If the ``shap`` package is not installed.
    """
    shap = importlib.import_module("shap")

    plt.figure(figsize=figsize)
    shap.summary_plot(
        shap_values,
        X,
        plot_type=plot_type,
        max_display=max_display,
        show=False,
    )

    fig = plt.gcf()
    ax = plt.gca()
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    fig.tight_layout()
    _maybe_save(fig, path)
    return fig, ax
