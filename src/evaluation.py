"""
Cross-validation evaluation utilities.

Provides MSE and R² scoring for a candidate model, plus a helper to
build a tidy comparison table across multiple candidate models.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score

CV_FOLDS = 5


def evaluate_model(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = CV_FOLDS,
) -> dict[str, float]:
    """
    Run cross-validated MSE and R² for a single model/feature combo.

    Returns
    -------
    dict[str, float]
        Keys: mse_mean, mse_sd, r2_mean, r2_sd.
    """
    mse_scores = cross_val_score(
        model, X, y, cv=cv, scoring="neg_mean_squared_error"
    )
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

    return {
        "mse_mean": -np.mean(mse_scores),  # un-negate for readability
        "mse_sd": np.std(mse_scores),
        "r2_mean": np.mean(r2_scores),
        "r2_sd": np.std(r2_scores),
    }


def compare_models(
    candidates: dict[str, tuple[BaseEstimator, pd.DataFrame]],
    y: pd.Series,
    cv: int = CV_FOLDS,
) -> pd.DataFrame:
    """
    Evaluate several (model, feature_matrix) pairs and return a sorted
    comparison table.

    Parameters
    ----------
    candidates : dict[str, tuple[estimator, X]]
        Maps a display name to (fitted-or-unfitted estimator, feature
        matrix to evaluate it on). Each estimator is re-fit internally
        by cross_val_score on each fold.
    y : pd.Series
        Regression target.

    Returns
    -------
    pd.DataFrame
        Indexed by model name, columns: mse_mean, mse_sd, r2_mean,
        r2_sd. Sorted by mse_mean ascending (best first).
    """
    rows = {}
    for name, (model, X) in candidates.items():
        rows[name] = evaluate_model(model, X, y, cv=cv)

    table = pd.DataFrame(rows).T
    return table.sort_values("mse_mean")


def r2_as_plain_language(r2: float) -> str:
    """
    Translate an R² value into a plain-language sentence suitable for
    a non-technical audience.
    """
    pct = abs(r2) * 100
    if r2 >= 0:
        return f"The model explains about {pct:.1f}% of the variation in the outcome."
    return (
        f"The model performs about {pct:.1f}% worse than simply guessing "
        "the average outcome for every case — i.e. it provides no "
        "predictive value here."
    )
