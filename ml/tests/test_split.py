"""Spatial split for the holdout: blocks are disjoint, reproducible and valid polygons."""

import pytest

from carbonscope_ml.landcover.split import make_grid, spatial_split
from helpers import STUDY_AREA
from carbonscope_ml.geojson import geojson_bbox

BBOX = geojson_bbox(STUDY_AREA)


def test_grid_covers_the_bounding_box_exactly():
    cells = make_grid(BBOX, grid=6)
    assert len(cells) == 36
    min_lon = min(c.bounds[0] for c in cells)
    min_lat = min(c.bounds[1] for c in cells)
    max_lon = max(c.bounds[2] for c in cells)
    max_lat = max(c.bounds[3] for c in cells)
    assert (min_lon, min_lat, max_lon, max_lat) == pytest.approx(BBOX)
    assert [c.cell_id for c in cells] == list(range(36))


def test_each_block_polygon_is_a_closed_ring():
    cell = make_grid(BBOX, grid=6)[0]
    ring = cell.polygon()[0]
    assert ring[0] == ring[-1]
    assert len(ring) == 5


def test_holdout_and_training_blocks_are_disjoint_and_cover_everything():
    split = spatial_split(BBOX, grid=6, holdout_fraction=0.2, seed=42)
    assert set(split.holdout_ids).isdisjoint(split.train_ids)
    assert sorted(split.holdout_ids + split.train_ids) == list(range(36))


def test_holdout_share_is_close_to_the_request():
    split = spatial_split(BBOX, grid=6, holdout_fraction=0.2, seed=42)
    assert len(split.holdout_ids) == 7          # round(36 * 0.2)
    assert len(split.holdout_polygons()) == 7


def test_same_seed_gives_the_same_split():
    first = spatial_split(BBOX, grid=6, seed=42)
    second = spatial_split(BBOX, grid=6, seed=42)
    assert first.holdout_ids == second.holdout_ids


def test_different_seed_can_give_a_different_split():
    first = spatial_split(BBOX, grid=6, seed=1)
    second = spatial_split(BBOX, grid=6, seed=2)
    assert first.holdout_ids != second.holdout_ids


@pytest.mark.parametrize("kwargs, message", [
    ({"grid": 1}, "at least 2 blocks"),
    ({"holdout_fraction": 0.0}, "between 0 and 1"),
    ({"holdout_fraction": 1.0}, "between 0 and 1"),
])
def test_invalid_split_settings_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        spatial_split(BBOX, **{"grid": 6, "holdout_fraction": 0.2, **kwargs})


def test_empty_bounding_box_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        make_grid((75.5, 13.2, 75.5, 13.4), grid=6)
