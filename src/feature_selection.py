"""
Sequential feature selection (forward and backward) for the Forest Fires model.

Both directions use plain LinearRegression as the internal scoring
estimator. NOTE: this means the selected subsets are optimal under a
*linear* assumption — they are not guaranteed to be the best feature
subsets for non-linear models (e.g. tree-based ensembles).
"""

import pandas as pd
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression


def select_features(
    final: pd.DataFrame,
    y: pd.Series,
    n_features: int,
    direction: str,
) -> list[str]:
    """
    Run SequentialFeatureSelector and return the selected feature names.

    Parameters
    ----------
    final : pd.DataFrame
        Full feature matrix to select from.
    y : pd.Series
        Regression target.
    n_features : int
        Number of features to select.
    direction : str
        "forward" or "backward".

    Returns
    -------
    list[str]
        Names of the selected features.
    """
    selector = SequentialFeatureSelector(
        estimator=LinearRegression(),
        n_features_to_select=n_features,
        direction=direction,
    )
    selector.fit(final, y)
    return list(selector.get_feature_names_out())


def run_all_subset_selections(
    final: pd.DataFrame,
    y: pd.Series,
    subset_sizes: tuple[int, ...] = (2, 4, 6, 8),
) -> dict[str, list[str]]:
    """
    Run forward and backward selection for each subset size in
    `subset_sizes`.

    Returns
    -------
    dict[str, list[str]]
        Keys like "forward_2", "backward_4", etc., mapping to selected
        feature name lists.
    """
    results = {}
    for n in subset_sizes:
        results[f"forward_{n}"] = select_features(final, y, n, "forward")
        results[f"backward_{n}"] = select_features(final, y, n, "backward")
    return results
