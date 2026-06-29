"""
Preprocessing pipeline for the Forest Fires dataset.

Steps (in order):
1. Log-transform the target (`area` -> `log_area`) to address extreme
   right-skew and zero-inflation.
2. Derive a binary `summer` indicator from `month`.
3. Impute missing values in the numeric weather features via KNN.
4. Standardize the imputed numeric features.
5. Reassemble the final feature matrix (`summer` + scaled numeric features).

IMPORTANT — pipeline ordering: scaling must happen AFTER imputation, and
any polynomial feature expansion (if added later) must happen BEFORE
scaling. Reversing these steps was an earlier bug in this project; see
project notes.
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

# Columns FFMC..rain occupy index 5:13 in the raw fires.csv layout.
NUMERIC_FEATURE_COLS = ["FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain"]
SUMMER_MONTHS = ["jun", "jul", "aug"]


def add_log_area(df: pd.DataFrame) -> pd.DataFrame:
    """Add `log_area = log(area + 1)` to address right-skew and zero-inflation."""
    df = df.copy()
    df["log_area"] = np.log(df["area"] + 1)
    return df


def add_summer_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Add a binary `summer` indicator (1 if month in jun/jul/aug, else 0)."""
    df = df.copy()
    df["summer"] = df["month"].isin(SUMMER_MONTHS).astype(int)
    return df


def impute_numeric_features(
    df: pd.DataFrame,
    feature_cols: list[str] = NUMERIC_FEATURE_COLS,
    n_neighbors: int = 3,
) -> pd.DataFrame:
    """
    Impute missing values in the numeric weather features using KNN.

    KNN imputation is chosen over mean/median imputation because nearby
    fires (in feature space) are expected to have similar burned-area
    outcomes, making neighbor-based imputation more representative than
    a single global statistic.
    """
    imputer = KNNImputer(missing_values=np.nan, n_neighbors=n_neighbors)
    imputed_array = imputer.fit_transform(df[feature_cols])
    return pd.DataFrame(imputed_array, columns=feature_cols, index=df.index)


def scale_features(imputed: pd.DataFrame) -> pd.DataFrame:
    """Standardize numeric features to zero mean / unit variance."""
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(imputed)
    return pd.DataFrame(scaled_array, columns=imputed.columns, index=imputed.index)


def build_final_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Run the full preprocessing pipeline and return the model-ready
    feature matrix and target.

    Returns
    -------
    final : pd.DataFrame
        `summer` + 8 standardized numeric weather features (9 columns).
    y : pd.Series
        `log_area`, the regression target.
    """
    df = add_log_area(df)
    df = add_summer_flag(df)

    imputed = impute_numeric_features(df)
    scaled = scale_features(imputed)

    final = pd.concat([df["summer"], scaled], axis=1)
    y = df["log_area"]

    print(final, y)
    return final, y
