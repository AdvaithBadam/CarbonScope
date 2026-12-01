"""Location filter, returned-feature count and scene counts, with a mocked `ee` module."""

from unittest import mock

import pytest

from carbonscope_ml import config
from carbonscope_ml.errors import EarthEngineError
from carbonscope_ml.landcover import sentinel


@pytest.fixture
def fake_ee():
    sentinel._initialised = False
    return mock.MagicMock(name="ee")


def test_without_a_region_scenes_are_not_filtered_by_location(fake_ee):
    sentinel.build_index_stack(fake_ee, 2024)
    fake_ee.ImageCollection.return_value.filterDate.return_value.filter.return_value.filterBounds.assert_not_called()


def test_with_a_region_only_scenes_overlapping_it_are_used(fake_ee):
    region = object()
    sentinel.build_index_stack(fake_ee, 2024, region=region)
    filtered = fake_ee.ImageCollection.return_value.filterDate.return_value.filter.return_value
    filtered.filterBounds.assert_called_once_with(region)


def test_region_is_a_rectangle_padded_around_the_points(fake_ee):
    points = [(75.6, 13.3), (75.7, 13.4)]
    sentinel._points_region(fake_ee, points)
    pad = sentinel.REGION_PADDING_DEGREES
    fake_ee.Geometry.Rectangle.assert_called_once_with(
        [75.6 - pad, 13.3 - pad, 75.7 + pad, 13.4 + pad]
    )


def test_point_index_series_uses_the_points_region_and_reports_returned_features(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    stack = mock.MagicMock(name="stack")
    stack.sampleRegions.return_value.getInfo.return_value = {"features": [
        {"properties": {"idx": 0, "ndvi_01": 0.4}},   # Earth Engine returned only one of two points
    ]}
    with mock.patch.object(sentinel, "build_index_stack", return_value=stack) as build:
        series = sentinel.point_index_series([(75.6, 13.3), (75.61, 13.31)], 2024)

    assert build.call_args.kwargs["region"] is fake_ee.Geometry.Rectangle.return_value
    assert series["features_returned"] == 1
    assert series["ndvi"][0, 0] == 0.4
    assert series["ndvi"].shape == (2, 12)


def test_point_index_series_with_no_points_reports_zero_features(monkeypatch):
    called = mock.MagicMock()
    monkeypatch.setattr(sentinel, "get_ee", called)
    assert sentinel.point_index_series([], 2024)["features_returned"] == 0
    called.assert_not_called()


def test_scene_counts_gives_one_count_per_month(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    collection = (fake_ee.ImageCollection.return_value.filterDate.return_value
                  .filter.return_value.filterBounds.return_value)
    collection.filterDate.return_value.size.return_value.getInfo.return_value = 7

    counts = sentinel.scene_counts([(75.6, 13.3)], 2024)

    assert counts == [7] * 12
    assert collection.filterDate.call_count == 12


def test_scene_counts_uses_the_harmonized_collection_and_cloud_limit(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    sentinel.scene_counts([(75.6, 13.3)], 2024)
    fake_ee.ImageCollection.assert_called_with(config.S2_COLLECTION)
    fake_ee.Filter.lt.assert_called_with("CLOUDY_PIXEL_PERCENTAGE", config.MAX_CLOUD_PERCENT)


def test_scene_counts_with_no_points_makes_no_call(monkeypatch):
    called = mock.MagicMock()
    monkeypatch.setattr(sentinel, "get_ee", called)
    assert sentinel.scene_counts([], 2024) == [0] * 12
    called.assert_not_called()


def test_scene_count_errors_are_wrapped(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    fake_ee.ImageCollection.side_effect = RuntimeError("quota")
    with pytest.raises(EarthEngineError, match="scene count failed"):
        sentinel.scene_counts([(75.6, 13.3)], 2024)
