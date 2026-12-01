"""Training and inference must build features the same way, in the same order."""

import numpy as np
import pytest

from carbonscope_ml.landcover.features import FEATURE_NAMES, build_feature_matrix, point_feature_vector
from helpers import monthly_series


def test_feature_names_are_fixed_and_ordered():
    assert FEATURE_NAMES == [
        "ndvi_mean", "ndvi_min", "ndvi_max", "ndvi_slope",
        "ndwi_mean", "ndwi_min", "ndwi_max", "ndwi_slope",
    ]


def test_matrix_rows_match_single_point_vectors():
    rng = np.random.default_rng(3)
    series = monthly_series(["tree_cover", "cropland", "permanent_water"], rng)
    matrix = build_feature_matrix(series)
    assert matrix.shape == (3, 8)
    for i in range(3):
        assert np.allclose(matrix[i], point_feature_vector(series["ndvi"][i], series["ndwi"][i]), equal_nan=True)


def test_ndvi_columns_come_before_ndwi_columns():
    ndvi = np.tile(np.linspace(0.1, 0.9, 12), (1, 1))
    ndwi = np.tile(np.linspace(-0.9, -0.1, 12), (1, 1))
    row = build_feature_matrix({"ndvi": ndvi, "ndwi": ndwi})[0]
    assert row[0] == pytest.approx(ndvi.mean())   # ndvi_mean is column 0
    assert row[4] == pytest.approx(ndwi.mean())   # ndwi_mean is column 4


def test_empty_series_gives_zero_rows_with_the_right_width():
    empty = {"ndvi": np.empty((0, 12)), "ndwi": np.empty((0, 12))}
    assert build_feature_matrix(empty).shape == (0, 8)


def test_mismatched_series_shapes_are_rejected():
    with pytest.raises(ValueError, match="same shape"):
        build_feature_matrix({"ndvi": np.zeros((2, 12)), "ndwi": np.zeros((3, 12))})


def test_wrong_month_count_is_rejected():
    with pytest.raises(ValueError, match="12"):
        build_feature_matrix({"ndvi": np.zeros((2, 6)), "ndwi": np.zeros((2, 6))})


def test_missing_months_do_not_break_the_feature_vector():
    series = np.full(12, np.nan)
    series[:3] = [0.2, 0.3, 0.4]
    vec = point_feature_vector(series, series)
    assert vec[0] == pytest.approx(0.3)     # mean of the three valid months
    assert vec[1] == pytest.approx(0.2)     # min
    assert vec[2] == pytest.approx(0.4)     # max
    assert np.isfinite(vec[3])              # slope from the valid months


def test_a_point_with_no_data_gives_all_nan_features():
    nothing = np.full(12, np.nan)
    vec = point_feature_vector(nothing, nothing)
    assert np.isnan(vec).all()
