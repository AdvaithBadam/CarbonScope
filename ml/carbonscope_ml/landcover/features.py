"""NDVI and NDWI features for each sample point.

- NDVI = (NIR - Red) / (NIR + Red)     -> high values mean green vegetation
- NDWI = (Green - NIR) / (Green + NIR) -> high values mean open water

For each index we keep 4 numbers per point:
mean, min, max over the year, and the trend slope (change per year).
So one point becomes an 8-number feature vector (see FEATURE_NAMES).
"""

import numpy as np

FEATURE_NAMES = [
    "ndvi_mean", "ndvi_min", "ndvi_max", "ndvi_slope",
    "ndwi_mean", "ndwi_min", "ndwi_max", "ndwi_slope",
]

# A slope bigger than this (per year) counts as increasing or decreasing.
TREND_THRESHOLD = 0.01


def normalized_difference(a, b):
    """(a - b) / (a + b), with NaN where a + b is zero."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom == 0, np.nan, (a - b) / denom)


def ndvi(nir, red):
    return normalized_difference(nir, red)


def ndwi(green, nir):
    return normalized_difference(green, nir)


def trend_slope(values, times_in_years=None):
    """Straight-line slope of values over time (change per year).

    values: one number per month. NaN values are skipped.
    times_in_years: optional time for each value. Default: month 0, 1, 2... as years (1/12 each).
    Returns NaN if fewer than 2 valid values.
    """
    v = np.asarray(values, dtype=float)
    if times_in_years is None:
        t = np.arange(len(v), dtype=float) / 12.0
    else:
        t = np.asarray(times_in_years, dtype=float)
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return float("nan")
    slope, _intercept = np.polyfit(t[ok], v[ok], 1)
    return float(slope)


def summarize_series(values):
    """[mean, min, max, slope] for one monthly series. All NaN if no data."""
    v = np.asarray(values, dtype=float)
    valid = v[~np.isnan(v)]
    if valid.size == 0:
        return [float("nan")] * 4
    return [float(valid.mean()), float(valid.min()), float(valid.max()), trend_slope(v)]


def point_feature_vector(ndvi_series, ndwi_series):
    """Build the 8 features (in FEATURE_NAMES order) for one point."""
    return np.array(summarize_series(ndvi_series) + summarize_series(ndwi_series), dtype=float)


def trend_label(slope):
    """Turn a slope into a word for the app: increasing, stable, decreasing."""
    if slope is None or np.isnan(slope):
        return "insufficient_data"
    if slope > TREND_THRESHOLD:
        return "increasing"
    if slope < -TREND_THRESHOLD:
        return "decreasing"
    return "stable"
