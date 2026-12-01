"""The sample parcel fixture (about 1.2 km2 inside Karnataka) screens end to end, offline.

The fixture is for testing only. Earth Engine is replaced by the fake, so these tests run
without credentials. The live check on real data is in test_live_ee.py.
"""

import json
from pathlib import Path

from carbonscope_ml import screen_land
from carbonscope_ml.geojson import validate_parcel

FIXTURE = Path(__file__).parent / "fixtures" / "sample_parcel_1km2.geojson"


def _parcel():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_is_a_valid_parcel_of_about_one_square_km():
    parcel = validate_parcel(_parcel())
    assert 1.0 < parcel.area_km2 < 1.4


def test_screen_land_on_the_sample_parcel_has_fractions_traffic_light_and_feedback(
        fake_sentinel, trained_model_file):
    result = screen_land(_parcel(), year=2024, n_points=40, model_path=trained_model_file)

    assert result["status"] == "ok"

    fractions = result["landcover"]["fractions"]
    assert fractions
    assert abs(sum(fractions.values()) - 1.0) < 1e-6

    assert result["traffic_light"] in {"green", "orange", "red"}
    assert isinstance(result["screening"]["flags"], list)
    assert isinstance(result["screening"]["notes"], list)

    feedback = result["feedback"]
    assert feedback["summary"]
    assert "not a decision that the parcel is ineligible" in feedback["summary"]
    headings = [section["heading"] for section in feedback["sections"]]
    assert "Result" in headings
    assert "Land-cover estimate" in headings
