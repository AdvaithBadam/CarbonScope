import json

import numpy as np
import pytest

from carbonscope_ml.landcover import pipeline, sentinel
from carbonscope_ml.landcover.predict import load_model

AOI = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[75.6, 13.3], [75.7, 13.3], [75.7, 13.4], [75.6, 13.4], [75.6, 13.3]]]}}

# Two fake land types with clearly different greenness and water.
TREE = {"ndvi": 0.7, "ndwi": -0.4, "label": "tree_cover"}
WATER = {"ndvi": 0.05, "ndwi": 0.5, "label": "permanent_water"}


def _fake_point_class(index):
    # Alternate classes so both appear in training and in the checked points.
    return TREE if index % 2 == 0 else WATER


@pytest.fixture
def fake_ee(monkeypatch):
    """Replace the Earth Engine functions with offline fakes."""
    rng = np.random.default_rng(0)

    def sample_points(geojson, n_points=200, seed=42):
        return [(75.6 + i * 1e-4, 13.3 + i * 1e-4) for i in range(n_points)]

    def point_index_series(points, year):
        ndvi = np.zeros((len(points), 12))
        ndwi = np.zeros((len(points), 12))
        for i in range(len(points)):
            c = _fake_point_class(i)
            ndvi[i] = c["ndvi"] + rng.normal(0, 0.02, 12)
            ndwi[i] = c["ndwi"] + rng.normal(0, 0.02, 12)
        return {"ndvi": ndvi, "ndwi": ndwi}

    def worldcover_labels(points):
        labels = [_fake_point_class(i)["label"] for i in range(len(points))]
        labels[0] = None  # one point with no WorldCover label
        return labels

    monkeypatch.setattr(sentinel, "sample_points", sample_points)
    monkeypatch.setattr(sentinel, "point_index_series", point_index_series)
    monkeypatch.setattr(sentinel, "worldcover_labels", worldcover_labels)


def _write_checked_csv(path, rows):
    lines = ["lon,lat,label"] + [f"{lon},{lat},{label}" for lon, lat, label in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_run_pipeline_trains_evaluates_and_saves(fake_ee, tmp_path):
    checked = _write_checked_csv(tmp_path / "checked.csv", [
        (75.6, 13.3, "tree_cover"),
        (75.61, 13.31, "permanent_water"),
        (75.62, 13.32, "tree_cover"),
        (75.63, 13.33, "permanent_water"),
    ])
    model_path = tmp_path / "models" / "landcover_rf.joblib"

    report = pipeline.run_pipeline(AOI, year=2024, n_points=40,
                                   model_path=model_path, checked_csv=checked)

    assert report["points_sampled"] == 40
    assert report["points_used_for_training"] == 39   # one point had no label
    assert report["evaluation"]["macro_f1"] > 0.9
    assert report["evaluation"]["n_points"] == 4
    assert model_path.exists()
    assert report["model_path"] == str(model_path)


def test_saved_model_can_be_loaded_and_predicts(fake_ee, tmp_path):
    model_path = tmp_path / "rf.joblib"
    pipeline.run_pipeline(AOI, year=2024, n_points=30, model_path=model_path)
    model = load_model(model_path)
    X = np.array([[0.7, 0.8, 0.9, 0.0, -0.4, -0.5, -0.3, 0.0]])
    assert model.predict(X)[0] == "tree_cover"


def test_run_pipeline_without_checked_csv_skips_evaluation(fake_ee, tmp_path):
    report = pipeline.run_pipeline(AOI, year=2024, n_points=20,
                                   model_path=tmp_path / "m.joblib")
    assert report["evaluation"] is None
    assert report["evaluation_labels"].startswith("none")


def test_report_is_json_serialisable(fake_ee, tmp_path):
    report = pipeline.run_pipeline(AOI, year=2024, n_points=20,
                                   model_path=tmp_path / "m.joblib")
    json.dumps(report)  # must not raise


def test_load_checked_points_rejects_unknown_label(tmp_path):
    bad = _write_checked_csv(tmp_path / "bad.csv", [(75.6, 13.3, "forest")])
    with pytest.raises(ValueError, match="Unknown labels"):
        pipeline.load_checked_points(bad)


def test_load_checked_points_reads_valid_rows(tmp_path):
    good = _write_checked_csv(tmp_path / "good.csv", [(75.6, 13.3, "cropland")])
    points, labels = pipeline.load_checked_points(good)
    assert points == [(75.6, 13.3)]
    assert labels == ["cropland"]


def test_run_pipeline_fails_when_no_worldcover_labels(fake_ee, monkeypatch, tmp_path):
    monkeypatch.setattr(sentinel, "worldcover_labels", lambda pts: [None] * len(pts))
    with pytest.raises(ValueError, match="No points had a WorldCover label"):
        pipeline.run_pipeline(AOI, year=2024, n_points=10, model_path=tmp_path / "m.joblib")


def test_main_writes_report_file(fake_ee, tmp_path):
    aoi_file = tmp_path / "aoi.geojson"
    aoi_file.write_text(json.dumps(AOI), encoding="utf-8")
    report_file = tmp_path / "report.json"
    pipeline.main([
        "--aoi", str(aoi_file),
        "--n-points", "20",
        "--model", str(tmp_path / "m.joblib"),
        "--report", str(report_file),
    ])
    saved = json.loads(report_file.read_text(encoding="utf-8"))
    assert saved["points_sampled"] == 20
