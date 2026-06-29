"""
Candidate model construction: plain linear regression, and Ridge/Lasso
with tuned regularization strength.

Tuning note: the alpha search must use a LOG-spaced grid
(np.logspace), not a linear one (np.linspace). Alpha's effect on the
loss is multiplicative, so a linear grid wastes candidates at the high
end and under-samples the low end. An earlier version of this project
used np.linspace and produced a tuned alpha pinned to the edge of the
grid for every range tried — a symptom of searching the wrong region,
not a converged optimum.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV


def fit_linear_model(X: pd.DataFrame, y: pd.Series) -> LinearRegression:
    """Fit a plain OLS LinearRegression on the given features."""
    model = LinearRegression()
    model.fit(X, y)
    return model


def tune_ridge_alpha(
    X: pd.DataFrame,
    y: pd.Series,
    alpha_grid: np.ndarray | None = None,
) -> RidgeCV:
    """
    Fit RidgeCV over a log-spaced alpha grid and return the fitted
    estimator (with `.alpha_` set to the CV-selected best value).
    """
    if alpha_grid is None:
        alpha_grid = np.logspace(-3, 3, num=2000)
    ridge = RidgeCV(alphas=alpha_grid)
    ridge.fit(X, y)
    return ridge


def tune_lasso_alpha(
    X: pd.DataFrame,
    y: pd.Series,
    alpha_grid: np.ndarray | None = None,
) -> LassoCV:
    """
    Fit LassoCV over a log-spaced alpha grid and return the fitted
    estimator.

    Known result for this dataset: LassoCV's selected alpha tends to
    pin at the maximum of whatever grid is supplied, because the
    weather features carry too little signal to survive any L1
    penalty — all coefficients collapse to zero, after which the CV
    score is flat with respect to alpha (any value above the
    collapse threshold gives an identical, constant prediction).
    This is a property of the data, not a sign the grid is wrong.
    """
    if alpha_grid is None:
        alpha_grid = np.logspace(-3, 3, num=2000)
    lasso = LassoCV(alphas=alpha_grid)
    lasso.fit(X, y)
    return lasso


def fit_ridge_with_fixed_alpha(
    X: pd.DataFrame, y: pd.Series, alpha: float
) -> RidgeCV:
    """Fit a Ridge model at a single, already-tuned alpha value."""
    ridge = RidgeCV(alphas=[alpha])
    ridge.fit(X, y)
    return ridge
