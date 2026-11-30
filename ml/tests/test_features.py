import math

import numpy as np
import pytest

from carbonscope_ml.landcover.features import (
    FEATURE_NAMES,
    ndvi,
    ndwi,
    point_feature_vector,
    trend_label,
    trend_slope,
)


def test_ndvi_known_values():
    # Dense forest: NIR much higher than red -> close to +1
    assert ndvi(0.5, 0.1) == pytest.approx((0.5 - 0.1) / (0.5 + 0.1))
    # Water: NIR lower than red -> negative
    assert ndvi(0.02, 0.05) < 0


def test_ndwi_known_values():
    # Water: green higher than NIR -> positive
    assert ndwi(0.3, 0.1) == pytest.approx((0.3 - 0.1) / (0.3 + 0.1))


def test_zero_denominator_gives_nan():
    assert math.isnan(ndvi(0.0, 0.0))


def test_ndvi_works_on_arrays():
    result = ndvi(np.array([0.5, 0.2]), np.array([0.1, 0.2]))
    assert result[0] == pytest.approx(0.4 / 0.6)
    assert result[1] == pytest.approx(0.0)


def test_trend_slope_of_straight_line():
    # One unit up per month = 12 units per year
    assert trend_slope(np.arange(12, dtype=float)) == pytest.approx(12.0)


def test_trend_slope_skips_nan():
    values = np.arange(12, dtype=float)
    values[3] = np.nan
    assert trend_slope(values) == pytest.approx(12.0)


def test_trend_slope_needs_two_values():
    assert math.isnan(trend_slope([np.nan, 0.5, np.nan]))


def test_point_feature_vector_has_eight_features():
    ndvi_series = np.linspace(0.2, 0.6, 12)
    ndwi_series = np.linspace(-0.1, 0.1, 12)
    vec = point_feature_vector(ndvi_series, ndwi_series)
    assert vec.shape == (len(FEATURE_NAMES),) == (8,)
    assert vec[0] == pytest.approx(ndvi_series.mean())   # ndvi_mean
    assert vec[1] == pytest.approx(0.2)                  # ndvi_min
    assert vec[2] == pytest.approx(0.6)                  # ndvi_max


def test_trend_label_thresholds():
    assert trend_label(0.05) == "increasing"
    assert trend_label(-0.05) == "decreasing"
    assert trend_label(0.001) == "stable"
    assert trend_label(float("nan")) == "insufficient_data"
