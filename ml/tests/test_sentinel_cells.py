"""The Earth Engine region for held-out blocks and training buffers (mocked ee)."""

from unittest import mock

import pytest

from carbonscope_ml import config
from carbonscope_ml.landcover import sentinel
from helpers import STUDY_AREA

CELLS = [[[[75.50, 13.20], [75.52, 13.20], [75.52, 13.22], [75.50, 13.22], [75.50, 13.20]]]]


@pytest.fixture
def fake_ee(monkeypatch):
    ee = mock.MagicMock(name="ee")
    monkeypatch.setattr(sentinel, "get_ee", lambda: ee)
    return ee


def test_cells_limit_the_region_to_the_held_out_blocks(fake_ee):
    sentinel._region(fake_ee, STUDY_AREA, cells=CELLS)
    fake_ee.Geometry.MultiPolygon.assert_called_with(CELLS)
    base = fake_ee.Geometry.return_value
    base.intersection.assert_called_once()
    assert base.intersection.call_args.args[1] == 1   # maxError in metres


def test_exclude_keeps_training_clear_of_the_blocks_by_the_buffer(fake_ee):
    sentinel._region(fake_ee, STUDY_AREA, exclude=CELLS)
    fake_ee.Geometry.MultiPolygon.assert_called_with(CELLS)
    buffered = fake_ee.Geometry.MultiPolygon.return_value.buffer
    buffered.assert_called_once_with(config.HOLDOUT_BUFFER_M)
    base = fake_ee.Geometry.return_value
    base.difference.assert_called_once()


def test_no_cells_and_no_exclude_leaves_the_study_area_as_it_is(fake_ee):
    region = sentinel._region(fake_ee, STUDY_AREA)
    assert region is fake_ee.Geometry.return_value
    fake_ee.Geometry.return_value.intersection.assert_not_called()
    fake_ee.Geometry.return_value.difference.assert_not_called()


def test_empty_cells_are_rejected(fake_ee):
    with pytest.raises(ValueError, match="cells must not be empty"):
        sentinel._region(fake_ee, STUDY_AREA, cells=[])


def test_stratified_sample_uses_the_cells_and_the_exclusion(fake_ee):
    sample = (fake_ee.ImageCollection.return_value.filterBounds.return_value
              .mosaic.return_value.select.return_value.stratifiedSample)
    sample.return_value.getInfo.return_value = {"features": []}
    sentinel.stratified_sample(STUDY_AREA, points_per_class=5, cells=CELLS, exclude=CELLS)
    base = fake_ee.Geometry.return_value
    base.intersection.assert_called_once()
    base.intersection.return_value.difference.assert_called_once()


def test_pixel_counts_use_the_same_region_as_sampling(fake_ee):
    chain = (fake_ee.ImageCollection.return_value.filterBounds.return_value
             .mosaic.return_value.select.return_value)
    chain.reduceRegion.return_value.getInfo.return_value = {"Map": {"10": 5}}
    counts = sentinel.worldcover_pixel_counts(STUDY_AREA, cells=CELLS)
    assert counts["tree_cover"] == 5
    fake_ee.Geometry.return_value.intersection.assert_called_once()


def test_random_points_inside_cells_use_the_cells(fake_ee):
    fake_ee.FeatureCollection.randomPoints.return_value.getInfo.return_value = {"features": [
        {"geometry": {"coordinates": [75.51, 13.21]}},
    ]}
    points = sentinel.sample_points(STUDY_AREA, n_points=1, seed=1, cells=CELLS)
    assert points == [(75.51, 13.21)]
    fake_ee.Geometry.return_value.intersection.assert_called_once()
