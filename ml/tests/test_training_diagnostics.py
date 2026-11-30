"""Training runs report where satellite data was lost. Earth Engine is replaced by the fake."""

import json

import pytest

from carbonscope_ml.errors import EarthEngineError, TrainingDataError
from carbonscope_ml.landcover import pipeline, sentinel
from helpers import STUDY_AREA


def test_no_complete_rows_reports_the_counts_and_the_likely_stage(fake_sentinel, tmp_path):
    fake_sentinel.nan_points = set(range(40))   # no point has any satellite value
    fake_sentinel.scene_counts_result = [30] * 12
    model = tmp_path / "m.joblib"

    with pytest.raises(TrainingDataError) as exc:
        pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=model)

    message = str(exc.value)
    assert message.startswith("No training rows have complete satellite features.")
    assert "Points sampled: 40" in message
    assert "Points with complete features: 0" in message
    assert "no NDVI value in any month" in message
    assert "Every pixel is masked" in message
    assert "Sentinel-2 scenes per month after filters: Jan=30" in message
    assert not model.exists()   # nothing is saved when training cannot run


def test_months_without_scenes_are_named_in_the_error(fake_sentinel, tmp_path):
    fake_sentinel.nan_points = set(range(40))
    fake_sentinel.scene_counts_result = [0] * 6 + [30] * 6   # no scenes January to June

    with pytest.raises(TrainingDataError) as exc:
        pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")

    assert "No Sentinel-2 scenes passed the filters in Jan, Feb, Mar, Apr, May, Jun." in str(exc.value)


def test_a_failed_scene_count_still_reports_the_sample_counts(fake_sentinel, tmp_path):
    fake_sentinel.nan_points = set(range(40))
    fake_sentinel.scene_counts_error = EarthEngineError("quota exceeded")

    with pytest.raises(TrainingDataError) as exc:
        pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")

    assert "Points sampled: 40" in str(exc.value)
    assert "Sentinel-2 scenes per month" not in str(exc.value)


def test_successful_run_records_the_diagnostics_in_the_report(fake_sentinel, tmp_path):
    report = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")

    diag = report["satellite_diagnostics"]
    assert diag["points_sampled"] == 40
    assert diag["features_returned"] == 40
    assert diag["points_complete"] == 40
    assert diag["points_discarded"] == 0
    assert sum(diag["discard_reasons"].values()) == 0


def test_points_that_earth_engine_did_not_return_are_visible_in_the_report(fake_sentinel, tmp_path, monkeypatch):
    original = fake_sentinel.point_index_series

    def fewer_features(points, year):
        series = original(points, year)
        series["features_returned"] = 30   # Earth Engine sent back 30 of 40 sample features
        return series

    monkeypatch.setattr(sentinel, "point_index_series", fewer_features)
    report = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")

    assert report["satellite_diagnostics"]["features_returned"] == 30
    assert report["satellite_diagnostics"]["points_sampled"] == 40


def test_diagnose_reports_without_training_or_saving(fake_sentinel, tmp_path, capsys):
    aoi = tmp_path / "area.geojson"
    aoi.write_text(json.dumps(STUDY_AREA), encoding="utf-8")
    model = tmp_path / "models" / "m.joblib"

    pipeline.main(["--aoi", str(aoi), "--n-points", "40", "--model", str(model), "--diagnose"])

    out = capsys.readouterr().out
    assert "Satellite diagnostics" in out
    assert "Points sampled: 40" in out
    assert "Sentinel-2 scenes per month after filters" in out
    assert not model.exists()


def test_diagnose_rejects_years_outside_the_supported_range(fake_sentinel, tmp_path):
    with pytest.raises(ValueError, match="year must be from"):
        pipeline.diagnose(STUDY_AREA, year=1990, n_points=40)
