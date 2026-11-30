import pytest

from carbonscope_ml import screen_land
from carbonscope_ml.description import build_feedback
from helpers import PARCEL


def _result(fake_sentinel, trained_model_file, **kwargs):
    return screen_land(PARCEL, n_points=40, model_path=trained_model_file, **kwargs)


def test_feedback_is_deterministic(fake_sentinel, trained_model_file):
    result = _result(fake_sentinel, trained_model_file)
    assert build_feedback(result) == build_feedback(result)


def test_feedback_reflects_the_structured_result(fake_sentinel, trained_model_file):
    result = _result(fake_sentinel, trained_model_file)
    text = result["feedback"]["text"]
    assert "Preliminary traffic light: ORANGE" in text
    assert "Tree cover: 70%" in text or "tree cover: 70%" in text
    assert "Information still missing" in text
    assert "Historical land-use evidence" in text


def test_each_section_states_its_basis(fake_sentinel, trained_model_file):
    result = _result(fake_sentinel, trained_model_file)
    by_heading = {s["heading"]: s["basis"] for s in result["feedback"]["sections"]}
    assert by_heading["What the satellite data shows"] == "observed_satellite"
    assert by_heading["Land-cover estimate"] == "model_prediction"
    assert by_heading["Methodology checks (BM FR05.002)"] == "methodology_check"
    assert by_heading["Information still missing"] == "missing_information"
    assert by_heading["Why this traffic light"] == "scoring_reason"
    assert by_heading["Assumptions"] == "assumption"


def test_model_estimate_is_described_as_not_field_verified(fake_sentinel, trained_model_file):
    result = _result(fake_sentinel, trained_model_file)
    assert "not on field checks" in result["feedback"]["text"]


def test_no_data_feedback_says_no_result_was_produced(fake_sentinel, trained_model_file):
    fake_sentinel.nan_points = set(range(40))
    result = _result(fake_sentinel, trained_model_file)
    text = result["feedback"]["text"]
    assert "No sample point in the parcel had usable Sentinel-2 data" in text
    assert "No land-cover shares were produced" in text


def test_feedback_contains_the_disclaimers(fake_sentinel, trained_model_file):
    result = _result(fake_sentinel, trained_model_file)
    text = result["feedback"]["text"]
    assert "not a validation, verification or certification" in text
    assert "does not mean the parcel is eligible" in text or "not eligibility" in text.lower()


def test_feedback_does_not_claim_eligibility_for_green(fake_sentinel, trained_model_file):
    fake_sentinel.class_for_point = lambda i, n: "cropland"
    result = _result(fake_sentinel, trained_model_file)
    assert result["traffic_light"] == "green"
    text = result["feedback"]["text"]
    assert "GREEN" in text
    assert "does not mean the parcel is eligible" in text


def test_build_feedback_works_on_a_minimal_hand_built_result():
    minimal = {
        "status": "ok",
        "meta": {"year": 2024},
        "data_quality": {"points_used": 10, "points_requested": 10},
        "landcover": {"fractions": {"cropland": 1.0}},
        "trends": {"ndvi": "stable", "ndwi": "decreasing"},
        "rules": {"checks": [], "missing_requirements": []},
        "scoring": {"traffic_light": "green", "score": 100, "summary": "s", "reasons": [], "basis": "b"},
        "limitations": ["l"],
        "disclaimers": ["d"],
    }
    feedback = build_feedback(minimal)
    assert "Water (NDWI) trend over the year: decreasing over the year." in feedback["text"]
    assert feedback["text"].endswith("\n")
