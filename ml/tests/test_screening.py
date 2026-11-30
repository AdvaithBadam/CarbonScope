import json
import logging

import pytest

from carbonscope_ml import config
from carbonscope_ml import (
    EarthEngineError,
    FeatureMismatchError,
    MLServiceError,
    ModelFormatError,
    ModelNotAvailableError,
    ParcelValidationError,
    screen_land,
    screen_parcel,
)
from helpers import PARCEL


def test_full_result_has_every_section(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, year=2024, n_points=40, model_path=trained_model_file)
    expected_keys = {
        "status", "service_version", "parcel", "data_quality", "landcover", "trends", "rules",
        "scoring", "traffic_light", "screening", "limitations", "disclaimers", "feedback", "meta",
    }
    assert expected_keys <= set(result)
    assert result["status"] == "ok"
    assert result["parcel"]["area_km2"] > 1.0
    assert result["data_quality"]["points_used"] == 40
    assert result["landcover"]["points_requested"] == 40


def test_landcover_fractions_and_trends_are_reported(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    fractions = result["landcover"]["fractions"]
    assert sum(fractions.values()) == pytest.approx(1.0, abs=0.01)
    assert fractions["tree_cover"] > 0.5
    assert result["trends"]["ndvi"] in {"increasing", "stable", "decreasing"}
    assert result["trends"]["ndwi"] in {"increasing", "stable", "decreasing"}


def test_top_level_traffic_light_matches_scoring(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["traffic_light"] == result["scoring"]["traffic_light"]
    assert result["traffic_light"] in {"green", "orange", "red"}


def test_mixed_parcel_gets_orange_with_review_reasons(fake_sentinel, trained_model_file):
    # 70% tree cover (review) and 30% water (wetland review): score 60, so orange.
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["traffic_light"] == "orange"
    review_ids = set(result["rules"]["review_checks"])
    assert "methodology.not_wetland" in review_ids
    assert "screening.existing_tree_cover" in review_ids
    assert result["scoring"]["score"] == 60


def test_wetland_dominated_parcel_is_red(fake_sentinel, trained_model_file):
    fake_sentinel.class_for_point = lambda i, n: "permanent_water"
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["traffic_light"] == "red"
    assert "methodology.not_wetland" in result["rules"]["failed_checks"]


def test_green_is_reported_only_as_passing_the_automated_screen(fake_sentinel, trained_model_file):
    fake_sentinel.class_for_point = lambda i, n: "cropland"
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["traffic_light"] == "green"
    text = result["scoring"]["summary"].lower()
    assert "does not mean the parcel is eligible" in text
    assert "documents listed as missing" in text


def test_missing_requirements_are_always_listed(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    ids = {item["id"] for item in result["rules"]["missing_requirements"]}
    assert {"doc.additionality", "doc.soil", "doc.historical_evidence"} <= ids


def test_limitations_and_disclaimers_are_present(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert any("historical" in text.lower() for text in result["limitations"])
    assert any("not a validation" in text for text in result["disclaimers"])
    assert any("not an official" in text.lower() or "No official" in text for text in result["disclaimers"])


def test_feedback_is_labelled_and_mentions_the_result(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    headings = [section["heading"] for section in result["feedback"]["sections"]]
    assert "Result" in headings
    assert "Information still missing" in headings
    bases = {section["basis"] for section in result["feedback"]["sections"]}
    assert {"observed_satellite", "model_prediction", "methodology_check", "assumption", "disclaimer"} <= bases
    assert "ORANGE" in result["feedback"]["text"]


def test_response_is_json_serialisable(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    json.dumps(result)


def test_screen_parcel_is_an_alias_for_screen_land(fake_sentinel, trained_model_file):
    result = screen_parcel(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["status"] == "ok"


def test_invalid_parcel_is_rejected_before_any_satellite_call(fake_sentinel, trained_model_file):
    bad = {"type": "Point", "coordinates": [75.6, 13.3]}
    with pytest.raises(ParcelValidationError):
        screen_land(bad, model_path=trained_model_file)
    assert fake_sentinel.sample_calls == 0


def test_swapped_coordinates_are_rejected_before_any_satellite_call(fake_sentinel, trained_model_file):
    swapped = {
        "type": "Feature",
        "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[[lat, lon] for lon, lat in ring]
                                                        for ring in PARCEL["geometry"]["coordinates"]]},
    }
    with pytest.raises(ParcelValidationError, match="outside the supported area"):
        screen_land(swapped, model_path=trained_model_file)
    assert fake_sentinel.sample_calls == 0


@pytest.mark.parametrize("kwargs, message", [
    ({"year": 2010}, "year must be"),
    ({"year": "2024"}, "year must be"),
    ({"year": True}, "year must be"),
    ({"n_points": 5}, "n_points must be"),
    ({"n_points": 5000}, "n_points must be"),
])
def test_invalid_year_or_point_count_is_rejected(fake_sentinel, trained_model_file, kwargs, message):
    with pytest.raises(ParcelValidationError, match=message):
        screen_land(PARCEL, model_path=trained_model_file, **kwargs)
    assert fake_sentinel.sample_calls == 0


def test_missing_model_raises_model_not_available(fake_sentinel, tmp_path):
    with pytest.raises(ModelNotAvailableError):
        screen_land(PARCEL, n_points=40, model_path=tmp_path / "missing.joblib")
    assert fake_sentinel.sample_calls == 0


def test_corrupt_model_is_reported_as_model_error_not_service_error(fake_sentinel, tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelFormatError):
        screen_land(PARCEL, n_points=40, model_path=bad)


def test_model_with_other_features_is_reported_as_feature_mismatch(fake_sentinel, tmp_path):
    import joblib
    from carbonscope_ml.landcover.features import FEATURE_NAMES
    bad = tmp_path / "other.joblib"
    joblib.dump({"format_version": config.MODEL_FORMAT_VERSION, "model": None, "feature_names": list(reversed(FEATURE_NAMES)),
                 "classes": [], "metadata": {}}, bad)
    with pytest.raises(FeatureMismatchError):
        screen_land(PARCEL, n_points=40, model_path=bad)


def test_earth_engine_sampling_failure_is_wrapped_and_hides_details(fake_sentinel, trained_model_file, caplog):
    fake_sentinel.sample_error = RuntimeError("secret-token-abc123 quota exceeded")
    with caplog.at_level(logging.ERROR):
        with pytest.raises(MLServiceError) as info:
            screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert "secret-token" not in str(info.value)
    assert "try again later" in str(info.value)
    # The real error is kept in the server log for debugging.
    assert any("Land-cover screening failed" in r.getMessage() for r in caplog.records)


def test_earth_engine_not_initialised_is_wrapped(fake_sentinel, trained_model_file):
    fake_sentinel.series_error = EarthEngineError("Earth Engine is not initialised")
    with pytest.raises(MLServiceError):
        screen_land(PARCEL, n_points=40, model_path=trained_model_file)


def test_no_usable_satellite_data_returns_explicit_status(fake_sentinel, trained_model_file):
    fake_sentinel.nan_points = set(range(40))
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["status"] == "no_satellite_data"
    assert result["landcover"]["fractions"] == {}
    assert result["trends"]["ndvi"] == "insufficient_data"
    assert result["traffic_light"] == "orange"
    assert "No usable satellite data" in " ".join(result["screening"]["notes"])


def test_partial_data_reduces_the_score_and_is_reported(fake_sentinel, trained_model_file):
    # Only the first 10 points (tree cover in the fake data) have usable satellite data
    fake_sentinel.nan_points = set(range(10, 40))
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["status"] == "ok"
    assert result["landcover"]["points_used"] == 10
    assert "data.coverage" in result["rules"]["review_checks"]
    assert result["traffic_light"] == "orange"
    assert result["scoring"]["score"] < 100
