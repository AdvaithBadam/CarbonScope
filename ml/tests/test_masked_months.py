"""Regression tests: masked months must not drop whole sample points.

Earth Engine's sampleRegions excludes a sample point when any band is masked at that point.
With 24 monthly bands, one cloudy month used to remove the point entirely, which left every
point without features. Masked months are now filled with a marker before sampling, and the
marker is turned back into NaN afterwards.
"""

import math
from unittest import mock

import numpy as np
import pytest

from carbonscope_ml.landcover import sentinel


@pytest.fixture
def fake_ee():
    sentinel._initialised = False
    return mock.MagicMock(name="ee")


def test_the_stack_is_unmasked_with_the_marker_before_sampling(fake_ee):
    composite = mock.MagicMock(name="composite")
    with mock.patch.object(sentinel, "_monthly_composite", return_value=composite):
        sentinel.build_index_stack(fake_ee, 2024)
    fake_ee.Image.cat.return_value.unmask.assert_called_once_with(sentinel.MISSING_INDEX_VALUE)


def test_the_marker_is_outside_the_valid_index_range():
    assert not -1.0 <= sentinel.MISSING_INDEX_VALUE <= 1.0


@pytest.mark.parametrize("sampled, expected", [
    (None, "nan"),        # Earth Engine returned no value
    (-2.0, "nan"),        # the masked-month marker
    (1.5, "nan"),         # impossible for NDVI or NDWI
    (float("nan"), "nan"),
    (0.25, 0.25),
    (-0.4, -0.4),
])
def test_only_valid_index_values_are_kept(sampled, expected):
    value = sentinel._index_value(sampled)
    if expected == "nan":
        assert math.isnan(value)
    else:
        assert value == expected


def test_a_point_with_a_masked_month_is_kept_and_that_month_is_nan(monkeypatch):
    fake_ee = mock.MagicMock(name="ee")
    monkeypatch.setattr(sentinel, "get_ee", lambda: fake_ee)
    stack = mock.MagicMock(name="stack")
    # Point 0 is masked in March (marker -2) but has data in every other month.
    # Point 1 has no data at all in any month, so its month values are the marker.
    point0 = {"idx": 0}
    point0.update({f"ndvi_{m:02d}": 0.5 for m in range(1, 13)})
    point0.update({f"ndwi_{m:02d}": -0.2 for m in range(1, 13)})
    point0["ndvi_03"] = -2.0
    point0["ndwi_03"] = -2.0
    point1 = {"idx": 1}
    point1.update({f"ndvi_{m:02d}": -2.0 for m in range(1, 13)})
    point1.update({f"ndwi_{m:02d}": -2.0 for m in range(1, 13)})
    stack.sampleRegions.return_value.getInfo.return_value = {"features": [
        {"properties": point0}, {"properties": point1},
    ]}

    with mock.patch.object(sentinel, "build_index_stack", return_value=stack):
        series = sentinel.point_index_series([(75.6, 13.3), (75.61, 13.31)], 2024)

    assert series["features_returned"] == 2          # neither point was dropped by Earth Engine
    assert series["ndvi"][0, 0] == 0.5
    assert math.isnan(series["ndvi"][0, 2])          # March: masked, so NaN
    assert np.isnan(series["ndvi"][1]).all()         # no data at all: NaN, not invented
    assert series["ndwi"][0, 2] != series["ndwi"][0, 2]   # NaN check for March NDWI too
