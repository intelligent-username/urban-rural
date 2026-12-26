"""Prepare regional data for training."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


Splits = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
Stats = dict[str, tuple[float, float]]
SplitsWithStats = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Stats]


def load_regions(file_path, *, geometry=True) -> pd.DataFrame:
    """Return one row per region, optionally merging its polygons."""
    import geopandas as gpd

    data = gpd.read_file(file_path, ignore_geometry=not geometry)
    data = data.dropna(subset=["GID_2", "DEGURBA_L1"])
    # Drop identifiers specific to subdivisions.
    data = data.drop(columns=["UID", *data.filter(regex=r"_[345]$").columns], errors="ignore")
    if geometry:
        return data.dissolve(by="GID_2", aggfunc="first", as_index=False, sort=False)
    # Subdivisions repeat the same regional totals.
    return data.drop_duplicates("GID_2")


def _training_rows(source):
    """Choose a subdivision by bounding box size and keep its interior point."""
    import shapely

    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA mmap_size=2147418112")
        layer, geom = db.execute(
            "SELECT table_name, column_name FROM gpkg_geometry_columns"
        ).fetchone()
        index = f"rtree_{layer}_{geom}".replace('"', '""')
        layer = layer.replace('"', '""')
        geom = geom.replace('"', '""')
        rows = pd.read_sql_query(
            f'SELECT fid, GID_2 FROM "{layer}" WHERE GID_2 IS NOT NULL AND DEGURBA_L1 IS NOT NULL',
            db, index_col="fid",
        )
        rows["size"] = pd.read_sql_query(
            f'SELECT id, (maxx-minx)*(maxy-miny) AS size FROM "{index}"', db, index_col="id"
        )["size"]
        ids = rows.groupby("GID_2", sort=False)["size"].idxmax()
        db.execute("CREATE TEMP TABLE selected (fid INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO selected VALUES (?)", ((int(i),) for i in ids))
        query = f'SELECT * FROM "{layer}" WHERE fid IN (SELECT fid FROM selected)'
        chunks = []
        for batch in pd.read_sql_query(query, db, chunksize=512):
            # GeoPackage geometry has an 8-byte header and a variable-length envelope.
            blobs = batch.pop(geom)
            offsets = (8, 40, 56, 56, 72)
            polygons = shapely.from_wkb([b[offsets[(b[3] >> 1) & 7]:] for b in blobs])
            points = shapely.point_on_surface(polygons)
            batch["longitude"] = shapely.get_x(points)
            batch["latitude"] = shapely.get_y(points)
            chunks.append(batch)
    data = pd.concat(chunks).set_index("fid").loc[ids.to_numpy()].reset_index(drop=True)
    return data.drop(columns=["UID", *data.filter(regex=r"_[345]$").columns], errors="ignore")

def load_training_regions(file_path) -> pd.DataFrame:
    """Cache regional attributes and coordinates without the polygon data."""
    source = Path(file_path).resolve()
    cache = source.with_suffix(".regions-v2.sqlite")
    if cache.exists() and cache.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        with closing(sqlite3.connect(cache)) as db:
            return pd.read_sql_query("SELECT * FROM regions", db)

    print("Building region cache from the spatial index...")
    table = _training_rows(source)

    # Publish only a complete cache, even if the notebook is interrupted.
    with TemporaryDirectory(dir=cache.parent) as folder:
        temp = Path(folder) / cache.name
        with closing(sqlite3.connect(temp)) as db:
            table.to_sql("regions", db, index=False)
        temp.replace(cache)
    return table


def import_data(file_path, features, *, return_stats=False) -> Splits | SplitsWithStats:
    """Return train, validation and test sets with optional scaling statistics."""
    if isinstance(file_path, pd.DataFrame):
        data = file_path
    elif Path(file_path).suffix.lower() == ".gpkg":
        data = load_regions(file_path)
    else:
        data = pd.read_csv(file_path)

    if "DEGURBA_L1" in data:
        data = prepare_target(data)
    return standardize_data(*split_data(data), features, return_stats=return_stats)


def prepare_target(data) -> pd.DataFrame:
    """Map rural areas to 0 and towns, suburbs and cities to 1."""
    target = data["DEGURBA_L1"].map({1: 0, 2: 1, 3: 1})
    labelled = data.loc[target.notna()].copy()
    labelled["target"] = target.loc[labelled.index].astype(int)
    return labelled


def standardize_data(train, val, test, features, *, return_stats=False) -> Splits | SplitsWithStats:
    """Use training means and scales for all three splits."""
    columns = list(features)
    mu = train[columns].mean()
    sigma = train[columns].std().replace(0, 1).fillna(1)
    stats = {col: (mu[col], sigma[col]) for col in columns}
    for split in (train, val, test):
        apply_standardization(split, stats)

    if return_stats:
        return train, val, test, stats
    return train, val, test


def apply_standardization(data, stats) -> None:
    """Scale selected columns in place."""
    for col, (mean, scale) in stats.items():
        data[col] = (data[col] - mean) / scale


def split_data(df: pd.DataFrame) -> Splits:
    """Split 90/5/5 by region, falling back to individual rows."""
    groups = df["GID_2"] if "GID_2" in df else pd.Series(np.arange(len(df)))
    if groups.isna().any():
        raise ValueError("Cannot split rows with missing GID_2")
    # Sorting makes splits independent of row order.
    ids = np.random.default_rng(seed=42).permutation(np.sort(groups.unique()))
    train_end = int(0.9 * len(ids))
    val_end = train_end + int(0.05 * len(ids))
    return tuple(df.iloc[groups.isin(part).to_numpy()].copy()
                 for part in np.split(ids, [train_end, val_end]))


if __name__ == "__main__":
    print("This is the data import module")
    print("Import and use it in pre-training")
