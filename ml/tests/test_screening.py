import json
import logging

import numpy as np
import pytest

from carbonscope_ml import (
    MLServiceError,
    ModelNotAvailableError,
    ParcelValidationError,
    screen_parcel,
)
from carbonscope_ml.landcover import sentinel
from carbonscope_ml.landcover.pipeline import build_feature_matrix
from carbonscope_ml.landcover.train import save_model, train_model

# About 1.2 km2 inside Karnataka
PARCEL = {
    "type": "Feature",
    "properties": {},
    "geometry": {"type": "Polygon", "coordinates": [[
        [75.60, 13.30], [75.61, 13.30], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30],
    ]]},
}

TREE = {"ndvi": 0.7, "ndwi": -0.4, "label": "tree_cover"}
WATER = {"ndvi": 0.05, "ndwi": 0.5, "label": "permanent_water"}


def _series(classes, rng, nan_points=()):
    ndvi = np.zeros((len(classes), 12))
    ndwi = np.zeros((len(classes), 12))
    for i, c in enumerate(classes):
        ndvi[i] = c["ndvi"] + rng.normal(0, 0.02, 12)
        ndwi[i] = c["ndwi"] + rng.normal(0, 0.02, 12)
        if i in nan_points:
            ndvi[i] = np.nan
            ndwi[i] = np.nan
    return {"ndvi": ndvi, "ndwi": ndwi}


@pytest.fixture
def model_file(tmp_path):
    """A small model trained on the same fake land types, saved to a temp file."""
    rng = np.random.default_rng(1)
    classes = [TREE] * 30 + [WATER] * 30
    X = build_feature_matrix(_series(classes, rng))
    y = np.array([c["label"] for c in classes])
    path = tmp_path / "landcover_rf.joblib"
    save_model(train_model(X, y), path)
    return path


@pytest.fixture
def fake_ee(monkeypatch):
    """Offline stand-in for Earth Engine. 70% tree points, 30% water points."""
    state = {"nan_points": (), "sample_error": None, "series_error": None, "sample_calls": 0}
    rng = np.random.default_rng(2)

    def sample_points(geojson, n_points=200, seed=42):
        state["sample_calls"] += 1
        if state["sample_error"] is not None:
            raise state["sample_error"]
        return [(75.6 + i * 1e-4, 13.3 + i * 1e-4) for i in range(n_points)]

    def point_index_series(points, year):
        if state["series_error"] is not None:
            raise state["series_error"]
        n = len(points)
        classes = [TREE if i < int(n * 0.7) else WATER for i in range(n)]
        return _series(classes, rng, nan_points=state["nan_points"])

    monkeypatch.setattr(sentinel, "sample_points", sample_points)
    monkeypatch.setattr(sentinel, "point_index_series", point_index_series)
    return state


def test_valid_parcel_returns_structured_response(fake_ee, model_file):
    result = screen_parcel(PARCEL, year=2024, n_points=40, model_path=model_file)

    assert result["status"] == "ok"
    assert result["parcel"]["area_km2"] > 1.0
    assert result["landcover"]["points_used"] == 40
    assert result["landcover"]["points_requested"] == 40
    assert sum(result["landcover"]["fractions"].values()) == pytest.approx(1.0, abs=0.01)
    assert result["landcover"]["fractions"]["tree_cover"] > 0.5
    assert result["trends"]["ndvi"] in {"increasing", "stable", "decreasing", "insufficient_data"}
    assert result["trends"]["ndwi"] in {"increasing", "stable", "decreasing", "insufficient_data"}


def test_screening_flags_and_traffic_light_are_not_invented(fake_ee, model_file):
    result = screen_parcel(PARCEL, n_points=40, model_path=model_file)
    codes = {flag["code"] for flag in result["screening"]["flags"]}
    assert "existing_tree_cover" in codes          # ~70% trees
    assert "water_or_wetland_present" in codes     # ~30% water
    assert result["screening"]["traffic_light"] is None   # left to the CCTS rules step


def test_limitations_always_mention_historical_evidence(fake_ee, model_file):
    result = screen_parcel(PARCEL, n_points=40, model_path=model_file)
    text = " ".join(result["limitations"]).lower()
    assert "historical" in text
    assert "not a validation" in text or "pre-eligibility" in text


def test_response_is_json_serialisable(fake_ee, model_file):
    result = screen_parcel(PARCEL, n_points=40, model_path=model_file)
    json.dumps(result)


def test_invalid_parcel_is_rejected_before_any_satellite_call(fake_ee, model_file):
    bad = {"type": "Point", "coordinates": [75.6, 13.3]}
    with pytest.raises(ParcelValidationError):
        screen_parcel(bad, model_path=model_file)
    assert fake_ee["sample_calls"] == 0


def test_swapped_coordinates_are_rejected_before_any_satellite_call(fake_ee, model_file):
    swapped = json.loads(json.dumps(PARCEL))
    swapped["geometry"]["coordinates"] = [[[lat, lon] for lon, lat in ring]
                                          for ring in swapped["geometry"]["coordinates"]]
    with pytest.raises(ParcelValidationError, match="outside the supported area"):
        screen_parcel(swapped, model_path=model_file)
    assert fake_ee["sample_calls"] == 0


@pytest.mark.parametrize("kwargs, message", [
    ({"year": 2010}, "year must be"),
    ({"year": "2024"}, "year must be"),
    ({"year": True}, "year must be"),
    ({"n_points": 5}, "n_points must be"),
    ({"n_points": 5000}, "n_points must be"),
])
def test_invalid_year_or_point_count_is_rejected(fake_ee, model_file, kwargs, message):
    with pytest.raises(ParcelValidationError, match=message):
        screen_parcel(PARCEL, model_path=model_file, **kwargs)
    assert fake_ee["sample_calls"] == 0


def test_missing_model_raises_model_not_available(fake_ee, tmp_path):
    with pytest.raises(ModelNotAvailableError):
        screen_parcel(PARCEL, n_points=40, model_path=tmp_path / "missing.joblib")
    assert fake_ee["sample_calls"] == 0


def test_earth_engine_sampling_failure_is_wrapped_and_hides_details(fake_ee, model_file, caplog):
    fake_ee["sample_error"] = RuntimeError("secret-token-abc123 quota exceeded")
    with caplog.at_level(logging.ERROR):
        with pytest.raises(MLServiceError) as info:
            screen_parcel(PARCEL, n_points=40, model_path=model_file)
    assert "secret-token" not in str(info.value)
    assert "try again later" in str(info.value)
    # The real error is kept in the server log for debugging.
    assert any("Land-cover screening failed" in r.getMessage() for r in caplog.records)


def test_earth_engine_series_failure_is_wrapped(fake_ee, model_file):
    fake_ee["series_error"] = ValueError("bad band name")
    with pytest.raises(MLServiceError):
        screen_parcel(PARCEL, n_points=40, model_path=model_file)


def test_no_usable_satellite_data_returns_explicit_status(fake_ee, model_file):
    fake_ee["nan_points"] = tuple(range(40))   # every point is NaN
    result = screen_parcel(PARCEL, n_points=40, model_path=model_file)
    assert result["status"] == "no_satellite_data"
    assert result["landcover"]["fractions"] == {}
    assert result["landcover"]["points_used"] == 0
    assert result["trends"]["ndvi"] == "insufficient_data"


def test_partial_data_adds_reliability_note(fake_ee, model_file):
    fake_ee["nan_points"] = tuple(range(30))   # only 10 of 40 points usable
    result = screen_parcel(PARCEL, n_points=40, model_path=model_file)
    assert result["status"] == "ok"
    assert result["landcover"]["points_used"] == 10
    assert any("less reliable" in note for note in result["screening"]["notes"])
