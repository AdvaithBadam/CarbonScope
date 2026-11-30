import pytest

from carbonscope_ml.geojson import validate_parcel
from carbonscope_ml.rules import evaluate_rules
from carbonscope_ml.rules import references as ref
from helpers import PARCEL


@pytest.fixture
def parcel():
    return validate_parcel(PARCEL)


def _landcover(fractions, used=40, requested=40):
    return {"fractions": fractions, "points_used": used, "points_requested": requested}


def _status(result, check_id):
    return next(c["status"] for c in result["checks"] if c["id"] == check_id)


def test_clean_cropland_parcel_passes_implemented_checks(parcel):
    result = evaluate_rules(parcel, _landcover({"cropland": 1.0}))
    assert result["overall"] == "passed_implemented_checks"
    assert result["passes_implemented_checks"] is True
    assert result["failed_checks"] == []
    assert result["review_checks"] == []


def test_wetland_at_fail_threshold_fails(parcel):
    result = evaluate_rules(parcel, _landcover({"permanent_water": 0.6, "tree_cover": 0.4}))
    assert _status(result, "methodology.not_wetland") == "fail"
    assert result["overall"] == "fail"
    assert "methodology.not_wetland" in result["failed_checks"]


def test_wetland_between_review_and_fail_needs_review(parcel):
    result = evaluate_rules(parcel, _landcover({"herbaceous_wetland": 0.2, "cropland": 0.8}))
    assert _status(result, "methodology.not_wetland") == "review"
    assert result["overall"] == "review"


def test_mangrove_signal_needs_review_under_fr05_001(parcel):
    result = evaluate_rules(parcel, _landcover({"mangroves": 0.1, "cropland": 0.9}))
    check = next(c for c in result["checks"] if c["id"] == "methodology.mangrove_scope")
    assert check["status"] == "review"
    assert "BM FR05.001" in check["explanation"]
    assert ref.FR05_001_SCOPE in check["reference"]


def test_soil_tools_additionality_are_unresolved_not_invented(parcel):
    result = evaluate_rules(parcel, _landcover({"cropland": 1.0}))
    for check_id in ("methodology.soil_disturbance", "methodology.tools", "methodology.additionality"):
        assert _status(result, check_id) == "unresolved"
    assert "methodology.soil_disturbance" in result["unresolved_checks"]


def test_historical_evidence_is_unresolved_and_marked_as_team_requirement(parcel):
    result = evaluate_rules(parcel, _landcover({"cropland": 1.0}))
    check = next(c for c in result["checks"] if c["id"] == "team.historical_evidence")
    assert check["status"] == "unresolved"
    assert check["kind"] == "team_requirement"
    assert "not a verified methodology clause" in check["reference"]


def test_references_only_cite_verified_clauses(parcel):
    result = evaluate_rules(parcel, _landcover({"cropland": 1.0}))
    joined = " | ".join(result["methodology_references"])
    assert "BM FR05.002 para 7(a)" in joined
    assert "BM FR05.002 para 7(b)" in joined
    assert "BM FR05.002 para 12" in joined
    assert "BM FR05.001 para 6" in joined


def test_missing_requirements_include_documents_with_references(parcel):
    result = evaluate_rules(parcel, _landcover({"cropland": 1.0}))
    missing = {item["id"]: item for item in result["missing_requirements"]}
    assert missing["doc.additionality"]["source"] == "methodology"
    assert "para 12" in missing["doc.additionality"]["reference"]
    assert missing["doc.historical_evidence"]["source"] == "team"
    assert all(item["description"] and item["reference"] for item in result["missing_requirements"])


def test_no_data_makes_satellite_checks_unresolved_and_coverage_a_review(parcel):
    result = evaluate_rules(parcel, _landcover({}, used=0, requested=40))
    assert _status(result, "methodology.not_wetland") == "unresolved"
    assert _status(result, "methodology.mangrove_scope") == "unresolved"
    assert _status(result, "screening.existing_tree_cover") == "unresolved"
    assert _status(result, "data.coverage") == "review"


def test_low_coverage_needs_review(parcel):
    result = evaluate_rules(parcel, _landcover({"cropland": 1.0}, used=10, requested=40))
    assert _status(result, "data.coverage") == "review"


def test_high_tree_cover_needs_review_but_is_not_a_methodology_fail(parcel):
    result = evaluate_rules(parcel, _landcover({"tree_cover": 0.8, "cropland": 0.2}))
    check = next(c for c in result["checks"] if c["id"] == "screening.existing_tree_cover")
    assert check["status"] == "review"
    assert check["kind"] == "screening_indicator"
    assert "does not define a forest threshold" in check["explanation"]
    assert result["failed_checks"] == []


def test_limitations_state_what_is_not_implemented(parcel):
    result = evaluate_rules(parcel, _landcover({"cropland": 1.0}))
    text = " ".join(result["limitations"])
    assert "Only the checks listed" in text
    assert "not found in the documents" in text


def test_every_check_has_status_explanation_and_basis(parcel):
    result = evaluate_rules(parcel, _landcover({"tree_cover": 0.5, "permanent_water": 0.2, "mangroves": 0.1}))
    for check in result["checks"]:
        assert check["status"] in {"pass", "fail", "review", "unresolved"}
        assert check["explanation"]
        assert check["basis"]
