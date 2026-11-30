"""Diagnostics: count usable and discarded points, and never invent values."""

import numpy as np

from carbonscope_ml.landcover.diagnostics import describe_series, format_report, likely_cause
from carbonscope_ml.landcover.features import build_feature_matrix

FULL = list(np.linspace(0.3, 0.6, 12))
NONE = [np.nan] * 12


def one_month(value=0.5):
    row = [np.nan] * 12
    row[3] = value
    return row


def six_point_series():
    """p0 complete, p1 no NDVI, p2 no NDWI, p3 one NDVI month, p4 one NDWI month, p5 nothing."""
    ndvi = [FULL, NONE, FULL, one_month(), FULL, NONE]
    ndwi = [FULL, FULL, NONE, FULL, one_month(), NONE]
    return {"ndvi": np.array(ndvi, float), "ndwi": np.array(ndwi, float)}


def test_points_are_counted_by_the_first_reason_they_are_discarded():
    series = six_point_series()
    X = build_feature_matrix(series)
    diag = describe_series(series, X, points_sampled=6, features_returned=6)

    assert diag["points_complete"] == 1
    assert diag["points_discarded"] == 5
    assert diag["discard_reasons"] == {
        "no_ndvi_values": 2,   # p1 and p5
        "no_ndwi_values": 1,   # p2
        "one_ndvi_month": 1,   # p3
        "one_ndwi_month": 1,   # p4
        "other": 0,
    }
    assert sum(diag["discard_reasons"].values()) == diag["points_discarded"]


def test_valid_counts_per_month_are_reported():
    series = six_point_series()
    X = build_feature_matrix(series)
    diag = describe_series(series, X, points_sampled=6, features_returned=6)
    # NDVI is valid for p0, p2, p4 in every month, and for p3 in month 4 (index 3)
    assert diag["valid_ndvi_per_month"] == [3, 3, 3, 4, 3, 3, 3, 3, 3, 3, 3, 3]
    # NDWI is valid for p0, p1, p3 in every month, and for p4 in month 4 (index 3)
    assert diag["valid_ndwi_per_month"] == [3, 3, 3, 4, 3, 3, 3, 3, 3, 3, 3, 3]


def test_discarded_points_keep_their_gaps_and_no_value_is_invented():
    series = six_point_series()
    X = build_feature_matrix(series)
    for i in (1, 2, 3, 4, 5):
        assert not np.isfinite(X[i]).all()
    assert np.isfinite(X[0]).all()


def test_points_without_a_label_are_counted_separately():
    series = six_point_series()
    X = build_feature_matrix(series)
    diag = describe_series(series, X, points_sampled=9, features_returned=6, points_without_label=3)
    assert diag["points_without_label"] == 3
    assert diag["points_sampled"] == 9


def test_report_states_the_counts_in_plain_words():
    series = six_point_series()
    X = build_feature_matrix(series)
    diag = describe_series(series, X, points_sampled=6, features_returned=6)
    text = format_report(diag)
    assert "Points sampled: 6" in text
    assert "Points with complete features: 1" in text
    assert "Points discarded: 5" in text
    assert "2 point(s): no NDVI value in any month" in text


def test_report_includes_scene_counts_when_given():
    series = six_point_series()
    X = build_feature_matrix(series)
    diag = describe_series(series, X, points_sampled=6, features_returned=6)
    text = format_report(diag, scene_counts=[0] * 6 + [12] * 6)
    assert "Sentinel-2 scenes per month after filters: Jan=0 Feb=0" in text
    assert "No Sentinel-2 scenes passed the filters in Jan, Feb, Mar, Apr, May, Jun." in text


def test_likely_cause_points_at_missing_scenes_then_masking_then_sampling():
    series = six_point_series()
    X = build_feature_matrix(series)
    diag = describe_series(series, X, points_sampled=6, features_returned=6)

    assert "No Sentinel-2 scenes passed" in likely_cause(diag, [0] * 12)

    empty = {"ndvi": np.full((4, 12), np.nan), "ndwi": np.full((4, 12), np.nan)}
    empty_diag = describe_series(empty, build_feature_matrix(empty), 4, 4)
    assert "Every pixel is masked" in likely_cause(empty_diag, [10] * 12)

    short = describe_series(series, X, points_sampled=10, features_returned=6)
    assert "returned values for only 6 of 10" in likely_cause(short)


def test_empty_input_gives_zero_counts_without_errors():
    empty = {"ndvi": np.zeros((0, 12)), "ndwi": np.zeros((0, 12))}
    X = build_feature_matrix(empty)
    diag = describe_series(empty, X, points_sampled=0, features_returned=0)
    assert diag["points_complete"] == 0
    assert diag["points_discarded"] == 0
    assert diag["valid_ndvi_per_month"] == [0] * 12
