import pytest

from carbonscope_ml import config
from carbonscope_ml.geojson import validate_parcel
from carbonscope_ml.rules import evaluate_rules
from carbonscope_ml.scoring import score_screening
from helpers import PARCEL


def _rules(fractions, used=40, requested=40):
    parcel = validate_parcel(PARCEL)
    landcover = {"fractions": fractions, "points_used": used, "points_requested": requested}
    return evaluate_rules(parcel, landcover), landcover


def test_clean_parcel_is_green_with_full_score():
    rules, lc = _rules({"cropland": 1.0})
    result = score_screening(rules, lc)
    assert result["traffic_light"] == "green"
    assert result["score"] == 100
    assert result["provisional"] is True


def test_failed_wetland_check_is_red_regardless_of_score():
    rules, lc = _rules({"permanent_water": 0.8, "cropland": 0.2})
    result = score_screening(rules, lc)
    assert result["traffic_light"] == "red"
    assert any(r["check_id"] == "methodology.not_wetland" and r["status"] == "fail" for r in result["reasons"])


def test_review_items_lower_score_and_make_it_orange():
    rules, lc = _rules({"tree_cover": 0.8, "cropland": 0.2})  # one review item
    result = score_screening(rules, lc)
    assert result["score"] == 100 - config.PENALTY_REVIEW
    assert result["traffic_light"] == "orange"


def test_two_review_items_give_the_expected_score():
    rules, lc = _rules({"tree_cover": 0.6, "permanent_water": 0.2, "cropland": 0.2})
    result = score_screening(rules, lc)
    assert result["score"] == 100 - 2 * config.PENALTY_REVIEW
    assert result["traffic_light"] == "orange"


def test_score_never_goes_below_zero():
    rules, lc = _rules({"tree_cover": 0.6, "permanent_water": 0.2, "mangroves": 0.1, "cropland": 0.1})
    rules["checks"] = [dict(c, status="review") for c in rules["checks"]]  # every check needs review
    result = score_screening(rules, lc)
    assert result["score"] == 0


def test_unresolved_checks_are_listed_but_do_not_lower_score_by_default():
    rules, lc = _rules({"cropland": 1.0})
    result = score_screening(rules, lc)
    unresolved_reasons = [r for r in result["reasons"] if r["status"] == "unresolved"]
    assert unresolved_reasons
    assert all("Needs document review" in r["text"] for r in unresolved_reasons)
    assert result["score"] == 100


def test_missing_data_is_never_green():
    rules, lc = _rules({}, used=0, requested=40)
    result = score_screening(rules, lc)
    assert result["traffic_light"] == "orange"


def test_low_coverage_is_never_green_even_with_full_score():
    rules, lc = _rules({"cropland": 1.0}, used=10, requested=40)
    result = score_screening(rules, lc)
    assert result["traffic_light"] == "orange"


def test_red_summary_asks_for_person_review():
    rules, lc = _rules({"permanent_water": 0.9, "cropland": 0.1})
    assert "reviewed by a person" in score_screening(rules, lc)["summary"]


def test_green_summary_never_implies_eligibility():
    rules, lc = _rules({"cropland": 1.0})
    result = score_screening(rules, lc)
    assert "does not mean the parcel is eligible" in result["summary"]
    assert "not eligibility" in result["green_means"].lower()


def test_scoring_states_the_basis_and_that_thresholds_are_provisional():
    rules, lc = _rules({"cropland": 1.0})
    result = score_screening(rules, lc)
    assert "require team confirmation" in result["basis"]


@pytest.mark.parametrize("green_min, expected", [(80, "green"), (101, "orange")])
def test_green_threshold_is_configurable(monkeypatch, green_min, expected):
    monkeypatch.setattr(config, "GREEN_MIN_SCORE", green_min)
    rules, lc = _rules({"cropland": 1.0})
    assert score_screening(rules, lc)["traffic_light"] == expected
