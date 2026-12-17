"""Split by region and standardize only explicitly selected numeric features."""

from pathlib import Path

import numpy as np
import pandas as pd


def import_data(file_path, features, *, return_stats=False):
    """Read CSV or GeoPackage and return train, validation, test and optionally scaling stats."""
    if Path(file_path).suffix.lower() == ".gpkg":
        import geopandas as gpd
        data = gpd.read_file(file_path)
    else:
        data = pd.read_csv(file_path)

    if "DEGURBA_L1" in data:
        data = prepare_target(data)
    return standardize_data(*split_data(data), features, return_stats=return_stats)


def prepare_target(data):
    """GHS-DUC codes: rural (1) vs towns/suburbs (2) and cities (3)."""
    target = data["DEGURBA_L1"].map({1: 0, 2: 1, 3: 1})
    labelled = data.loc[target.notna()].copy()
    labelled["target"] = target.loc[labelled.index].astype(int)
    return labelled


def standardize_data(train, val, test, features, *, return_stats=False):
    """Fit on training rows only. Leave labels, IDs and other columns untouched."""
    columns = list(features)
    mu = train[columns].mean()
    sigma = train[columns].std().replace(0, 1).fillna(1)
    stats = {col: (mu[col], sigma[col]) for col in columns}
    for split in (train, val, test):
        apply_standardization(split, stats)

    if return_stats:
        return train, val, test, stats
    return train, val, test


def apply_standardization(data, stats):
    """Apply saved training means and scales in place, including to unseen data."""
    for col, (mean, scale) in stats.items():
        data[col] = (data[col] - mean) / scale


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split 90/5/5 by level-2 region, or by row for data without region IDs."""
    groups = df["GID_2"] if "GID_2" in df else pd.Series(np.arange(len(df)))
    if groups.isna().any():
        raise ValueError("Cannot split rows with missing GID_2")
    ids = np.random.default_rng(seed=42).permutation(groups.unique())
    train_end = int(0.9 * len(ids))
    val_end = train_end + int(0.05 * len(ids))
    return tuple(df.iloc[groups.isin(part).to_numpy()].copy()
                 for part in np.split(ids, [train_end, val_end]))
