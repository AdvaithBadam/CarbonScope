"""Earth Engine code tested with a mocked `ee` module. No network access is needed."""

import sys
from unittest import mock

import numpy as np
import pytest

from carbonscope_ml import config
from carbonscope_ml.errors import EarthEngineError
from carbonscope_ml.landcover import sentinel


@pytest.fixture
def fake_ee():
    sentinel._initialised = False
    return mock.MagicMock(name="ee")


def test_missing_earthengine_package_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "ee", None)  # `import ee` raises ImportError
    sentinel._initialised = False
    with pytest.raises(EarthEngineError, match="earthengine-api package is not installed"):
        sentinel.get_ee()


def test_failed_initialisation_is_not_silent(monkeypatch, fake_ee):
    fake_ee.Initialize.side_effect = Exception("no credentials")
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.delenv("EE_PROJECT", raising=False)
    sentinel._initialised = False
    with pytest.raises(EarthEngineError, match="earthengine authenticate"):
        sentinel.get_ee()
    assert sentinel._initialised is False


def test_initialisation_uses_the_project_from_the_environment(monkeypatch, fake_ee):
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.setenv("EE_PROJECT", "my-test-project")
    sentinel._initialised = False
    assert sentinel.get_ee() is fake_ee
    fake_ee.Initialize.assert_called_once_with(project="my-test-project")
    sentinel.get_ee()  # second call does not initialise again
    assert fake_ee.Initialize.call_count == 1


def test_build_index_stack_uses_harmonized_sentinel2_with_cloud_filter(fake_ee):
    sentinel.build_index_stack(fake_ee, 2024)
    fake_ee.ImageCollection.assert_called_with(config.S2_COLLECTION)
    fake_ee.Filter.lt.assert_called_with("CLOUDY_PIXEL_PERCENTAGE", config.MAX_CLOUD_PERCENT)


def test_build_index_stack_filters_the_requested_calendar_year(fake_ee):
    fake_ee.ImageCollection.return_value.filterDate.assert_not_called()
    sentinel.build_index_stack(fake_ee, 2023)
    fake_ee.ImageCollection.return_value.filterDate.assert_called_with("2023-01-01", "2024-01-01")


def test_cloud_mask_uses_the_scl_band_and_every_bad_class(fake_ee):
    image = mock.MagicMock(name="image")
    sentinel._cloud_free_reflectance(fake_ee, image)
    image.select.assert_any_call(config.SCL_BAND)
    scl = image.select.return_value
    tested = [c.args[0] for c in scl.eq.call_args_list]
    assert tested == list(config.SCL_BAD_CLASSES)


def test_reflectance_is_scaled_without_a_second_offset(fake_ee):
    """HARMONIZED already shifts newer scenes to the older value range, so no BOA offset is added.
    Adding it again would subtract 0.1 from every reflectance in 2022 and later."""
    image = mock.MagicMock(name="image")
    sentinel._cloud_free_reflectance(fake_ee, image)
    image.propertyNames.assert_not_called()
    image.get.assert_not_called()
    image.select.assert_any_call(list(config.S2_BANDS))
    bands = image.select.return_value
    bands.add.assert_not_called()
    bands.divide.assert_called_once_with(10000)


def test_empty_month_falls_back_to_a_fully_masked_image(fake_ee):
    collection = mock.MagicMock(name="collection")
    sentinel._monthly_composite(fake_ee, collection, 2024, 3)
    fake_ee.Algorithms.If.assert_called_once()
    assert len(fake_ee.Algorithms.If.call_args.args) == 3  # condition, median, fallback
    fake_ee.Image.constant.assert_any_call([0, 0, 0])
    # The fallback is fully masked: the bands are renamed, then masked with a zero image
    renamed = fake_ee.Image.constant.return_value.rename.return_value
    renamed.updateMask.assert_called_once()


def test_index_stack_has_ndvi_and_ndwi_for_every_month_in_order(fake_ee):
    composite = mock.MagicMock(name="composite")
    with mock.patch.object(sentinel, "_monthly_composite", return_value=composite) as monthly:
        sentinel.build_index_stack(fake_ee, 2024)
    assert monthly.call_count == 12
    renamed = [c.args[0] for c in composite.normalizedDifference.return_value.rename.call_args_list]
    expected = [name for m in range(1, 13) for name in (f"ndvi_{m:02d}", f"ndwi_{m:02d}")]
    assert renamed == expected


def test_ndvi_and_ndwi_use_the_correct_bands(fake_ee):
    composite = mock.MagicMock(name="composite")
    with mock.patch.object(sentinel, "_monthly_composite", return_value=composite):
        sentinel.build_index_stack(fake_ee, 2024)
    calls = [c.args[0] for c in composite.normalizedDifference.call_args_list]
    assert calls[0] == ["B8", "B4"]   # NDVI = (NIR - Red) / (NIR + Red)
    assert calls[1] == ["B3", "B8"]   # NDWI = (Green - NIR) / (Green + NIR)


def test_point_index_series_maps_sampled_values_to_months_and_points(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    stack = mock.MagicMock(name="stack")
    stack.sampleRegions.return_value.getInfo.return_value = {"features": [
        {"properties": {"idx": 0, "ndvi_01": 0.5, "ndwi_01": -0.2, "ndvi_12": 0.6}},
        {"properties": {"idx": 1, "ndvi_01": None, "ndwi_01": None}},  # masked point
    ]}
    with mock.patch.object(sentinel, "build_index_stack", return_value=stack):
        series = sentinel.point_index_series([(75.6, 13.3), (75.61, 13.31)], 2024)
    assert series["ndvi"].shape == (2, 12)
    assert series["ndvi"][0, 0] == 0.5
    assert series["ndvi"][0, 11] == 0.6
    assert series["ndwi"][0, 0] == -0.2
    assert np.isnan(series["ndvi"][1, 0])   # missing value stays NaN


def test_point_index_series_with_no_points_makes_no_earth_engine_call(monkeypatch):
    called = mock.MagicMock()
    monkeypatch.setattr(sentinel, "get_ee", called)
    series = sentinel.point_index_series([], 2024)
    assert series["ndvi"].shape == (0, 12)
    called.assert_not_called()


def test_point_index_series_wraps_earth_engine_errors(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    with mock.patch.object(sentinel, "build_index_stack", side_effect=RuntimeError("quota")):
        with pytest.raises(EarthEngineError, match="Sentinel-2 sampling failed for 2024"):
            sentinel.point_index_series([(75.6, 13.3)], 2024)


def test_sample_points_returns_coordinates_in_lon_lat_order(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    fake_ee.FeatureCollection.randomPoints.return_value.getInfo.return_value = {"features": [
        {"geometry": {"coordinates": [75.6, 13.3]}},
        {"geometry": {"coordinates": [75.61, 13.31]}},
    ]}
    points = sentinel.sample_points({"type": "Polygon", "coordinates": []}, n_points=2)
    assert points == [(75.6, 13.3), (75.61, 13.31)]


def test_sample_points_wraps_errors(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    fake_ee.FeatureCollection.randomPoints.side_effect = RuntimeError("boom")
    with pytest.raises(EarthEngineError, match="Random point sampling failed"):
        sentinel.sample_points({"type": "Polygon", "coordinates": []}, n_points=2)


def test_worldcover_labels_map_codes_to_names_and_keep_unknown_as_none(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    sampled = (fake_ee.ImageCollection.return_value.filterBounds.return_value
               .mosaic.return_value.select.return_value.sampleRegions)
    sampled.return_value.getInfo.return_value = {
        "features": [
            {"properties": {"idx": 0, "Map": 10}},    # tree_cover
            {"properties": {"idx": 1, "Map": 80}},    # permanent_water
            {"properties": {"idx": 2, "Map": 999}},   # unknown code
        ]
    }
    labels = sentinel.worldcover_labels([(1.0, 1.0), (1.1, 1.1), (1.2, 1.2)])
    assert labels == ["tree_cover", "permanent_water", None]


def test_worldcover_is_read_as_a_mosaic_of_tiles_not_a_single_image(monkeypatch, fake_ee):
    """WorldCover v200 is an ImageCollection. ee.Image() on it fails with
    'Image.load: Asset ... is not an Image', so the code must never call ee.Image for it."""
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    sentinel.worldcover_labels([(75.6, 13.3), (75.61, 13.31)])

    fake_ee.ImageCollection.assert_called_once_with(config.WORLDCOVER_COLLECTION)
    fake_ee.Image.assert_not_called()
    fake_ee.Geometry.MultiPoint.assert_called_once_with([[75.6, 13.3], [75.61, 13.31]])
    tiles = fake_ee.ImageCollection.return_value.filterBounds
    tiles.assert_called_once_with(fake_ee.Geometry.MultiPoint.return_value)
    tiles.return_value.mosaic.return_value.select.assert_called_once_with("Map")


def test_worldcover_samples_the_map_band_at_each_point(monkeypatch, fake_ee):
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    band = fake_ee.ImageCollection.return_value.filterBounds.return_value.mosaic.return_value.select.return_value
    band.sampleRegions.return_value.getInfo.return_value = {"features": []}
    sentinel.worldcover_labels([(75.6, 13.3)])
    kwargs = band.sampleRegions.call_args.kwargs
    assert kwargs["geometries"] is False
    assert kwargs["scale"] == config.SCALE_METERS
    assert kwargs["collection"] is fake_ee.FeatureCollection.return_value


def test_worldcover_labels_with_no_points_make_no_call(monkeypatch):
    called = mock.MagicMock()
    monkeypatch.setattr(sentinel, "get_ee", called)
    assert sentinel.worldcover_labels([]) == []
    called.assert_not_called()
