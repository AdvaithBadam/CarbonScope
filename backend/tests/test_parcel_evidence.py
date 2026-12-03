from io import BytesIO
import json
from pathlib import Path

from fastapi import HTTPException
import pytest

from backend.app import climate, observations


PARCEL = json.loads((Path(__file__).resolve().parents[2] /
                     "frontend/src/examples/cropland.geojson").read_text())


@pytest.mark.parametrize("rate,expected", [(2.0, 730), (0, 0), (-999, None)])
def test_annual_rainfall_and_missing_values(monkeypatch, rate, expected):
    data = {"parameters": {"PRECTOTCORR": {"units": "mm/day"}},
            "properties": {"parameter": {"PRECTOTCORR": {"ANN": rate}}}}
    monkeypatch.setattr(climate, "urlopen", lambda *args, **kw: BytesIO(json.dumps(data).encode()))
    if expected is None:
        with pytest.raises(HTTPException) as error:
            climate.rainfall(PARCEL)
        assert error.value.status_code == 502
    else:
        assert climate.rainfall(PARCEL)["annual_mm"] == expected


def test_cloudy_scene_does_not_replace_better_parcel_coverage(monkeypatch):
    scenes = [{"id": "partial"}, {"id": "cloudy"}, {"id": "clear"}]
    response = json.dumps({"features": scenes}).encode()
    monkeypatch.setattr(observations, "urlopen", lambda *args, **kw: BytesIO(response))
    samples = iter([{"usable": 3, "inside": 10}, None, {"usable": 10, "inside": 10}])
    monkeypatch.setattr(observations, "measure", lambda *args: next(samples))
    assert observations.observe(PARCEL) == {"usable": 10, "inside": 10}
