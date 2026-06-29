"""
Data loading utilities for the UCI Forest Fires dataset.

Source: https://archive.ics.uci.edu/dataset/162/forest+fires
"""

import pandas as pd


def load_fires_data(path: str = "data/fires.csv") -> pd.DataFrame:
    """
    Load the Forest Fires dataset from a CSV file.

    Parameters
    ----------
    path : str
        Path to the fires.csv file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with columns: X, Y, month, day, FFMC, DMC, DC,
        ISI, temp, RH, wind, rain, area.
    """
    return pd.read_csv(path)


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Report the count and percentage of missing values per column.

    Returns
    -------
    pd.DataFrame
        One row per column, with `missing_count` and `missing_pct`.
    """
    missing_count = df.isna().sum()
    not_na = df.notna().sum()
    missing_pct = (missing_count / not_na.replace(0, pd.NA) * 100).round(1)

    return pd.DataFrame(
        {"missing_count": missing_count, "missing_pct": missing_pct}
    )
