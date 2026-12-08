"""Data cleaning and feature engineering for the freight-rate model.

The same functions are applied to train, validation and the December chart
rows, so the model never sees a differently-processed row at predict time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
TARGET = "posted_rate"


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def date_level_signals(*frames: pd.DataFrame) -> pd.DataFrame:
    """Per-date medians of market_index / quote_signal pooled over every frame.

    market_index is almost entirely a date-level signal (std within a date is
    ~0.025 vs ~0.17 between dates), so the pooled per-date median is a good fill
    for missing values and for the synthetic December chart rows.  Only feature
    columns (no target) are used, so pooling train + validation is not leakage.
    """
    both = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
    out = both.groupby("date").median().rename(columns=lambda c: f"{c}_date_median")
    # trailing 7-day mean of the date-level quote_signal median (weekly cycle removed)
    out["qs_7d"] = out["quote_signal_date_median"].rolling(7, min_periods=1).mean()
    return out


def clean(df: pd.DataFrame, signals: pd.DataFrame, weight_median: float) -> pd.DataFrame:
    """Fix data-quality problems. Never drops rows (validation must stay at 12,000)."""
    out = df.copy()
    out = out.join(signals, on="date")
    # negative weights are sign errors: |w| lies exactly in the valid 5,000-47,500 range
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs()
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].fillna(weight_median)
    # missing market_index -> median of that date
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(out["market_index_date_median"])
    out["quote_signal"] = out["quote_signal"].fillna(out["quote_signal_date_median"])
    return out


def build_features(df: pd.DataFrame, use_quote_signal: bool = True) -> pd.DataFrame:
    """Numeric feature matrix. Deliberately has NO month / day-of-year / raw-date column:
    training stops in October and trees cannot extrapolate calendar time. Time enters only
    through market_index (date-level) and day-of-week (stable weekly cycle)."""
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["haversine"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    X["distance_vs_haversine"] = df["distance"] / X["haversine"].clip(lower=1)
    X["weight"] = df["weight"]
    X["market_index"] = df["market_index"]
    X["dow"] = df["date"].dt.dayofweek
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[c] = df[c]
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    if use_quote_signal:
        X["quote_signal"] = df["quote_signal"]
        # date-level market level: carries the slow upward drift in rates that
        # market_index alone does not (see README / report)
        X["qs_date_median"] = df["quote_signal_date_median"]
        X["qs_dev"] = df["quote_signal"] - df["quote_signal_date_median"]
        X["qs_date_median_7d"] = df["qs_7d"]
    return X
