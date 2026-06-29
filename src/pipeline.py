"""
End-to-end pipeline orchestration for the Forest Fires burned-area
prediction project.
"""

import pandas as pd

from . import evaluation, feature_selection, models, preprocessing
from .data_loading import load_fires_data


def run_pipeline(data_path: str = "data/fires.csv") -> pd.DataFrame:
    """
    Run the full pipeline: load -> preprocess -> select features ->
    fit candidate models -> cross-validate -> return comparison table.

    Returns
    -------
    pd.DataFrame
        Comparison table (see evaluation.compare_models), sorted by
        MSE ascending.
    """
    # 1. Load and preprocess
    df = load_fires_data(data_path)
    final, y = preprocessing.build_final_feature_matrix(df)

    # 2. Feature selection (forward/backward, sizes 2/4/6/8)
    selections = feature_selection.run_all_subset_selections(final, y)

    # 3. Tune Ridge/Lasso alpha on the full feature set
    ridge_tuned = models.tune_ridge_alpha(final, y)
    best_alpha = ridge_tuned.alpha_

    # 4. Build candidate (model, X) pairs for comparison
    candidates: dict[str, tuple] = {
        "Reference (full LinearRegression)": (
            models.fit_linear_model(final, y),
            final,
        ),
        "Ridge (full feature set, tuned alpha)": (
            models.fit_ridge_with_fixed_alpha(final, y, best_alpha),
            final,
        ),
    }

    for name, feature_cols in selections.items():
        X_subset = final[feature_cols]
        linear_subset_model = models.fit_linear_model(X_subset, y)
        candidates[f"Linear ({name})"] = (linear_subset_model, X_subset)

        ridge_subset_model = models.fit_ridge_with_fixed_alpha(
            X_subset, y, best_alpha
        )
        candidates[f"Ridge ({name})"] = (ridge_subset_model, X_subset)

    # 5. Cross-validate everything and compare
    comparison = evaluation.compare_models(candidates, y)
    return comparison


def print_summary(comparison: pd.DataFrame) -> None:
    """Print the comparison table and a plain-language summary of the best model."""
    print(comparison.to_string(float_format=lambda v: f"{v:.4f}"))
    print()

    best_name = comparison.index[0]
    best_r2 = comparison.loc[best_name, "r2_mean"]
    print(f"Best model: {best_name}")
    print(evaluation.r2_as_plain_language(best_r2))
