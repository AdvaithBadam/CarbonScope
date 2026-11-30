import re

import pytest

from carbonscope_ml.geojson import ParcelValidationError, polygon_area_km2, validate_parcel

# About 1.2 km2 near Shivamogga, Karnataka (inside the supported area).
SMALL_RING = [[75.60, 13.30], [75.61, 13.30], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30]]


def _feature(ring=SMALL_RING):
    return {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def test_valid_feature_is_accepted_and_area_is_reasonable():
    parcel = validate_parcel(_feature())
    assert parcel.feature["geometry"]["type"] == "Polygon"
    assert 1.0 < parcel.area_km2 < 1.5
    assert parcel.bbox == (75.60, 13.30, 75.61, 13.31)


def test_bare_polygon_geometry_is_accepted():
    geometry = {"type": "Polygon", "coordinates": [SMALL_RING]}
    assert validate_parcel(geometry).area_km2 > 0


def test_area_helper_known_square():
    # 0.1 degree x 0.1 degree square near the equator is about 11.1 km x 11.1 km
    ring = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1), (0.0, 0.0)]
    assert polygon_area_km2(ring) == pytest.approx(123.4, rel=0.02)


@pytest.mark.parametrize("bad_input, expected", [
    (None, "must be a GeoJSON object"),
    ("not a dict", "must be a GeoJSON object"),
    ({"type": "Point", "coordinates": [75.6, 13.3]}, 'must be "Feature" or "Polygon"'),
    ({"type": "Feature", "geometry": None}, "must be a Polygon"),
    ({"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": [[SMALL_RING]]}},
     "MultiPolygon is not supported"),
    ({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": []}}, "no coordinates"),
    ({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [SMALL_RING, SMALL_RING]}},
     "holes are not supported"),
    ({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[75.6, 13.3], [75.61, 13.3], [75.6, 13.3]]]}},
     "at least 3 corners"),
    (_feature([[75.60, 13.30], [75.61, 13.30], [75.61, 13.31], [75.60, 13.31]]), "must be closed"),
    (_feature([[75.60, 13.30], [75.61, "13.30"], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30]]),
     "must be [longitude, latitude] with numbers"),
    (_feature([[75.60, 13.30], [75.61, True], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30]]),
     "must be [longitude, latitude] with numbers"),
    (_feature([[75.60, 13.30], [float("nan"), 13.30], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30]]),
     "must be [longitude, latitude] with numbers"),
    (_feature([[200.0, 13.30], [200.1, 13.30], [200.1, 13.31], [200.0, 13.31], [200.0, 13.30]]),
     "out of range"),
    # Swapped order: [lat, lon] looks like a point in the Indian Ocean / outside Karnataka
    (_feature([[13.30, 75.60], [13.30, 75.61], [13.31, 75.61], [13.31, 75.60], [13.30, 75.60]]),
     "outside the supported area"),
    # Far outside India
    (_feature([[-0.10, 51.50], [-0.09, 51.50], [-0.09, 51.51], [-0.10, 51.51], [-0.10, 51.50]]),
     "outside the supported area"),
    # Tiny parcel: about 0.0001 km2
    (_feature([[75.600, 13.300], [75.6001, 13.300], [75.6001, 13.3001], [75.600, 13.3001], [75.600, 13.300]]),
     "too small"),
    # Large parcel: about 120 km2
    (_feature([[75.60, 13.30], [75.70, 13.30], [75.70, 13.40], [75.60, 13.40], [75.60, 13.30]]),
     "too large"),
])
def test_invalid_parcels_are_rejected_with_a_clear_message(bad_input, expected):
    with pytest.raises(ParcelValidationError, match=re.escape(expected)):
        validate_parcel(bad_input)


def test_error_list_contains_all_problems_for_out_of_range_input():
    bad = _feature([[200.0, 95.0], [200.1, 95.0], [200.1, 95.1], [200.0, 95.1], [200.0, 95.0]])
    with pytest.raises(ParcelValidationError) as info:
        validate_parcel(bad)
    assert info.value.errors
    assert any("out of range" in e for e in info.value.errors)
