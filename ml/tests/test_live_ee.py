"""Live Earth Engine checks. They use real satellite data and need credentials.

Skipped unless the environment variable CARBONSCOPE_LIVE_EE=1 is set. On a machine that has
run `earthengine authenticate` and set a project, run from ml/:

    CARBONSCOPE_LIVE_EE=1 python -m pytest tests/test_live_ee.py -v
"""

import numpy as np
import pytest

from carbonscope_ml.landcover import sentinel
from carbonscope_ml.landcover.features import build_feature_matrix
from carbonscope_ml.landcover.predict import load_bundle

# Small polygon near Shivamogga, Karnataka (about 0.5 km2)
SMALL_AREA = {
    "type": "Feature",
    "properties": {},
    "geometry": {"type": "Polygon", "coordinates": [[
        [75.600, 13.300], [75.605, 13.300], [75.605, 13.305], [75.600, 13.305], [75.600, 13.300],
    ]]},
}


@pytest.mark.live
def test_earth_engine_initialises(live_ee_enabled):
    ee = sentinel.get_ee()
    assert ee is not None


@pytest.mark.live
def test_random_points_fall_inside_the_area(live_ee_enabled):
    points = sentinel.sample_points(SMALL_AREA, n_points=10, seed=1)
    assert 1 <= len(points) <= 10
    for lon, lat in points:
        assert 75.599 <= lon <= 75.606
        assert 13.299 <= lat <= 13.306


@pytest.mark.live
def test_monthly_series_has_the_expected_shape_and_values(live_ee_enabled):
    points = sentinel.sample_points(SMALL_AREA, n_points=10, seed=1)
    series = sentinel.point_index_series(points, 2024)
    # Earth Engine must return every sample point, even where some months are masked
    assert series["features_returned"] == len(points)
    assert series["ndvi"].shape == (len(points), 12)
    assert series["ndwi"].shape == (len(points), 12)
    valid = series["ndvi"][~np.isnan(series["ndvi"])]
    assert valid.size > 0, "no usable NDVI values at all: check the year and the area"
    assert np.all((valid >= -1) & (valid <= 1))


@pytest.mark.live
def test_worldcover_labels_are_known_class_names(live_ee_enabled):
    points = sentinel.sample_points(SMALL_AREA, n_points=10, seed=1)
    labels = sentinel.worldcover_labels(points)
    assert len(labels) == len(points)
    known = [label for label in labels if label is not None]
    assert known
    assert all(label in {"tree_cover", "shrubland", "grassland", "cropland", "built_up", "bare_sparse",
                         "snow_ice", "permanent_water", "herbaceous_wetland", "mangroves", "moss_lichen"}
               for label in known)


@pytest.mark.live
def test_features_from_live_data_are_finite_for_most_points(live_ee_enabled):
    points = sentinel.sample_points(SMALL_AREA, n_points=10, seed=1)
    X = build_feature_matrix(sentinel.point_index_series(points, 2024))
    complete = ~np.isnan(X).any(axis=1)
    assert complete.mean() >= 0.5


@pytest.mark.live
def test_saved_model_can_screen_the_small_area_end_to_end(live_ee_enabled):
    from carbonscope_ml import screen_land
    from carbonscope_ml.landcover.predict import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("No trained model in ml/models/ yet: run the training pipeline first")
    bundle = load_bundle(DEFAULT_MODEL_PATH)
    assert bundle["feature_names"]
    result = screen_land(SMALL_AREA, year=2024, n_points=50)
    assert result["traffic_light"] in {"green", "orange", "red"}
    assert result["feedback"]["text"]


@pytest.mark.live
def test_stratified_sample_gives_no_duplicates_and_at_most_the_quota_per_class(live_ee_enabled):
    points, labels = sentinel.stratified_sample(SMALL_AREA, points_per_class=5, seed=1)
    assert len(points) == len(set(points))
    assert len(points) == len(labels)
    for name in set(labels):
        assert labels.count(name) <= 5
