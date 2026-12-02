import pytest

from backend.app.worldcover import assessment_kind


@pytest.mark.parametrize(("counts", "expected"), [
    ({"tree_cover": 144}, "verify_trees"),
    ({"cropland": 9977, "tree_cover": 4010, "shrubland": 393, "grassland": 20}, "check_farming"),
    ({"permanent_water": 50, "tree_cover": 50}, "water_conflict"),
    ({"herbaceous_wetland": 10, "grassland": 90}, "verify_wetland"),
    ({"mangroves": 5, "tree_cover": 95}, "verify_wetland"),
    ({"built_up": 100}, "verify_planting_area"),
    ({"grassland": 100}, "explore_planting"),
])
def test_worldcover_application_guidance(counts, expected):
    assert assessment_kind(counts) == expected
