import json

import numpy as np
import pytest

from carbonscope_ml.errors import TrainingDataError
from carbonscope_ml.landcover import pipeline, sentinel
from carbonscope_ml.landcover.features import FEATURE_NAMES
from carbonscope_ml.landcover.predict import load_bundle, metadata_path_for
from helpers import STUDY_AREA


def _write_checked_csv(path, rows, header="lon,lat,label"):
    lines = [header] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_run_pipeline_trains_evaluates_and_saves(fake_sentinel, tmp_path):
    # Alternate classes so the checked points (tree, water, tree, water) match their satellite profiles
    fake_sentinel.class_for_point = lambda i, n: "tree_cover" if i % 2 == 0 else "permanent_water"
    checked = _write_checked_csv(tmp_path / "checked.csv", [
        (75.6, 13.3, "tree_cover"),
        (75.61, 13.31, "permanent_water"),
        (75.62, 13.32, "tree_cover"),
        (75.63, 13.33, "permanent_water"),
    ])
    model_path = tmp_path / "models" / "landcover_rf.joblib"

    report = pipeline.run_pipeline(STUDY_AREA, year=2024, n_points=40,
                                   model_path=model_path, checked_csv=checked)

    # Two classes are present in the fake map: 5 points each (the per-class quota), 10 in total.
    assert report["n_points_sampled"] == 10
    assert report["n_training_points"] == 10
    assert report["evaluation"]["macro_f1"] > 0.9
    assert report["evaluation"]["n_points"] == 4
    assert report["classes_unseen_in_training"] == []
    assert model_path.exists()
    assert report["model_path"] == str(model_path)


def test_bundle_metadata_records_what_was_trained_on(fake_sentinel, tmp_path):
    model_path = tmp_path / "m.joblib"
    pipeline.run_pipeline(STUDY_AREA, year=2024, n_points=40, model_path=model_path)
    bundle = load_bundle(model_path)
    meta = bundle["metadata"]
    assert bundle["feature_names"] == FEATURE_NAMES
    assert meta["year"] == 2024
    assert meta["random_state"] == 42
    # The fake map has tree and water pixels only: 5 points per class.
    assert meta["class_counts"] == {"permanent_water": 5, "tree_cover": 5}
    assert meta["n_training_points"] == 10
    assert "COPERNICUS/S2_SR_HARMONIZED" in meta["data_sources"]["satellite"]
    assert "ESA/WorldCover/v200" in meta["data_sources"]["labels"]
    assert "2021" in meta["data_sources"]["label_year_note"]
    assert meta["library_versions"]["scikit-learn"]
    assert metadata_path_for(model_path).exists()


def test_pipeline_is_reproducible_with_the_same_seed(fake_sentinel, tmp_path):
    first = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "a.joblib")
    # Reset the fake satellite noise so both runs see the same input data
    fake_sentinel.rng = np.random.default_rng(7)
    second = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "b.joblib")
    assert first["class_counts"] == second["class_counts"]
    a = load_bundle(tmp_path / "a.joblib")["model"]
    b = load_bundle(tmp_path / "b.joblib")["model"]
    X = np.random.default_rng(0).normal(0.3, 0.3, size=(20, 8))
    assert list(a.predict(X)) == list(b.predict(X))


def test_saved_model_predicts_with_the_same_features(fake_sentinel, tmp_path):
    model_path = tmp_path / "m.joblib"
    pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=model_path)
    from carbonscope_ml.landcover.predict import predict_points
    X = np.array([[0.7, 0.8, 0.9, 0.0, -0.4, -0.5, -0.3, 0.0]])
    assert predict_points(load_bundle(model_path), X)[0] == "tree_cover"


def test_run_pipeline_without_checked_csv_skips_evaluation(fake_sentinel, tmp_path):
    report = pipeline.run_pipeline(STUDY_AREA, n_points=20, model_path=tmp_path / "m.joblib")
    assert report["evaluation"] is None
    assert report["evaluation_labels"].startswith("none")


def test_report_is_json_serialisable(fake_sentinel, tmp_path):
    report = pipeline.run_pipeline(STUDY_AREA, n_points=20, model_path=tmp_path / "m.joblib")
    json.dumps(report)  # must not raise


def test_checked_csv_with_unknown_label_is_rejected(tmp_path):
    bad = _write_checked_csv(tmp_path / "bad.csv", [(75.6, 13.3, "forest")])
    with pytest.raises(TrainingDataError, match="Invalid rows in checked CSV"):
        pipeline.load_checked_points(bad)


def test_checked_csv_with_non_numeric_coordinates_is_rejected(tmp_path):
    bad = _write_checked_csv(tmp_path / "bad.csv", [("abc", 13.3, "cropland")])
    with pytest.raises(TrainingDataError, match="coordinates are not numbers"):
        pipeline.load_checked_points(bad)


def test_checked_csv_missing_columns_is_rejected(tmp_path):
    bad = _write_checked_csv(tmp_path / "bad.csv", [(75.6, 13.3)], header="lon,lat")
    with pytest.raises(TrainingDataError, match="must have the columns"):
        pipeline.load_checked_points(bad)


def test_checked_csv_empty_is_rejected(tmp_path):
    empty = _write_checked_csv(tmp_path / "empty.csv", [])
    with pytest.raises(TrainingDataError, match="No rows found"):
        pipeline.load_checked_points(empty)


def test_checked_csv_valid_rows_are_read(tmp_path):
    good = _write_checked_csv(tmp_path / "good.csv", [(75.6, 13.3, "cropland")])
    points, labels = pipeline.load_checked_points(good)
    assert points == [(75.6, 13.3)]
    assert labels == ["cropland"]


def test_no_worldcover_pixels_stops_training(fake_sentinel, tmp_path):
    fake_sentinel.worldcover_for_point = lambda i, n: None
    with pytest.raises(TrainingDataError, match="No land-cover pixels were found"):
        pipeline.run_pipeline(STUDY_AREA, n_points=20, model_path=tmp_path / "m.joblib")
    assert not (tmp_path / "m.joblib").exists()


def test_too_few_points_per_class_stops_training(fake_sentinel, tmp_path):
    # 30 points, but only 3 of them are cropland
    fake_sentinel.worldcover_for_point = lambda i, n: "cropland" if i < 3 else "tree_cover"
    with pytest.raises(TrainingDataError, match="Too few samples per class"):
        pipeline.run_pipeline(STUDY_AREA, n_points=30, model_path=tmp_path / "m.joblib")
    assert not (tmp_path / "m.joblib").exists()


def test_single_class_stops_training(fake_sentinel, tmp_path):
    fake_sentinel.worldcover_for_point = lambda i, n: "tree_cover"
    with pytest.raises(TrainingDataError, match="at least 2"):
        pipeline.run_pipeline(STUDY_AREA, n_points=20, model_path=tmp_path / "m.joblib")


def test_unknown_year_is_rejected_before_any_call(fake_sentinel, tmp_path):
    with pytest.raises(ValueError, match="year must be"):
        pipeline.run_pipeline(STUDY_AREA, year=1990, n_points=20, model_path=tmp_path / "m.joblib")
    assert fake_sentinel.sample_calls == 0


def test_no_stratified_points_stops_training(fake_sentinel, tmp_path, monkeypatch):
    monkeypatch.setattr(sentinel, "stratified_sample", lambda *a, **k: ([], []))
    with pytest.raises(TrainingDataError, match="No land-cover pixels"):
        pipeline.run_pipeline(STUDY_AREA, n_points=20, model_path=tmp_path / "m.joblib")


def test_main_writes_report_file(fake_sentinel, tmp_path):
    aoi_file = tmp_path / "aoi.geojson"
    aoi_file.write_text(json.dumps(STUDY_AREA), encoding="utf-8")
    report_file = tmp_path / "report.json"
    pipeline.main([
        "--aoi", str(aoi_file),
        "--n-points", "20",
        "--model", str(tmp_path / "m.joblib"),
        "--report", str(report_file),
    ])
    saved = json.loads(report_file.read_text(encoding="utf-8"))
    assert saved["n_points_sampled"] == 10
