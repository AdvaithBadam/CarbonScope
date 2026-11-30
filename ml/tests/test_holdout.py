"""Spatial holdout evaluation on the offline map: no leakage, reproducible, clear outputs."""

import json

import pytest

from carbonscope_ml import config
from carbonscope_ml.landcover import holdout, sentinel
from carbonscope_ml.landcover.holdout import format_summary, run_holdout_evaluation
from helpers import STUDY_AREA

N_POINTS = 60


@pytest.fixture
def small_buffer(monkeypatch):
    # The test map is only 0.2 degrees wide, so use a 300 m buffer instead of the 2 km default.
    monkeypatch.setattr(config, "HOLDOUT_BUFFER_M", 300)
    return 300 / 111000.0


def _inside(point, polygons, buffer_deg=0.0):
    lon, lat = point
    for polygon in polygons:
        ring = polygon[0]
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]
        if (min(lons) - buffer_deg <= lon <= max(lons) + buffer_deg
                and min(lats) - buffer_deg <= lat <= max(lats) + buffer_deg):
            return True
    return False


@pytest.fixture
def recorded_sampling(fake_sentinel, monkeypatch):
    """Record every point the holdout run samples, with the region it was asked for."""
    records = []
    original_strat = sentinel.stratified_sample
    original_random = sentinel.sample_points

    def stratified(*args, **kwargs):
        points, labels = original_strat(*args, **kwargs)
        records.append(("stratified", kwargs, points))
        return points, labels

    def random_points(*args, **kwargs):
        points = original_random(*args, **kwargs)
        records.append(("random", kwargs, points))
        return points

    monkeypatch.setattr(sentinel, "stratified_sample", stratified)
    monkeypatch.setattr(sentinel, "sample_points", random_points)
    return records


def test_report_has_the_sections_and_valid_numbers(fake_sentinel, small_buffer):
    report = run_holdout_evaluation(STUDY_AREA, year=2024, n_points=N_POINTS, seed=42)

    assert report["report"] == "holdout_evaluation"
    assert report["design"]["grid"] == config.HOLDOUT_GRID
    assert len(report["design"]["holdout_block_ids"]) == 7
    assert report["reference"]["field_verified"] is False
    assert report["features"]["year"] == 2024
    assert report["reference"]["map_year"] == config.WORLDCOVER_YEAR == 2021

    for key in ("holdout_stratified", "holdout_natural"):
        block = report[key]
        assert 0.0 <= block["overall_accuracy"] <= 1.0
        assert 0.0 <= block["balanced_accuracy"] <= 1.0
        assert 0.0 <= block["macro_f1"] <= 1.0
        counts = block["confusion_matrix"]["counts"]
        assert sum(sum(row) for row in counts) == block["n_points"]
    shares = report["holdout_natural"]["land_cover_shares"]
    assert 0.0 <= shares["total_variation_distance"] <= 1.0
    assert abs(sum(v["reference_share"] for v in shares["per_class"].values()) - 1.0) < 1e-3
    json.dumps(report)   # must be serialisable


def test_training_and_holdout_points_never_overlap(fake_sentinel, small_buffer, recorded_sampling):
    run_holdout_evaluation(STUDY_AREA, year=2024, n_points=N_POINTS, seed=42)

    training = [p for kind, kw, pts in recorded_sampling if kind == "stratified" and "exclude" in kw for p in pts]
    holdout = [p for kind, kw, pts in recorded_sampling if "cells" in kw for p in pts]
    assert training and holdout
    assert set(training).isdisjoint(holdout)


def test_no_training_point_is_inside_a_held_out_block_or_its_buffer(
        fake_sentinel, small_buffer, recorded_sampling):
    run_holdout_evaluation(STUDY_AREA, year=2024, n_points=N_POINTS, seed=42)

    training_calls = [(kw, pts) for kind, kw, pts in recorded_sampling if kind == "stratified" and "exclude" in kw]
    assert training_calls, "training never sampled with the holdout excluded"
    for kwargs, points in training_calls:
        assert not any(_inside(p, kwargs["exclude"], small_buffer) for p in points)


def test_every_holdout_point_is_inside_a_held_out_block(fake_sentinel, small_buffer, recorded_sampling):
    run_holdout_evaluation(STUDY_AREA, year=2024, n_points=N_POINTS, seed=42)

    holdout_calls = [(kw, pts) for kind, kw, pts in recorded_sampling if "cells" in kw]
    assert len(holdout_calls) == 2          # stratified and natural
    for kwargs, points in holdout_calls:
        assert points, "a holdout sample came back empty"
        assert all(_inside(p, kwargs["cells"]) for p in points)


def test_same_seed_gives_the_same_report(fake_sentinel, small_buffer):
    first = run_holdout_evaluation(STUDY_AREA, year=2024, n_points=N_POINTS, seed=42)
    second = run_holdout_evaluation(STUDY_AREA, year=2024, n_points=N_POINTS, seed=42)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_summary_states_what_is_measured_and_the_temporal_mismatch(fake_sentinel, small_buffer):
    report = run_holdout_evaluation(STUDY_AREA, year=2024, n_points=N_POINTS, seed=42)
    text = format_summary(report)
    assert "agreement with ESA WorldCover" in text
    assert "not field-verified" in text
    assert "2024" in text and "2021" in text
    assert "## Natural holdout" in text
    assert "## Stratified holdout" in text
    assert "Confusion matrix" in text
    assert "Land-cover shares on the natural holdout" in text
    assert "Total variation distance" in text


def test_cli_writes_the_json_and_the_summary(fake_sentinel, small_buffer, tmp_path):
    aoi = tmp_path / "area.geojson"
    aoi.write_text(json.dumps(STUDY_AREA), encoding="utf-8")
    report_path = tmp_path / "out" / "holdout.json"
    holdout.main(["--aoi", str(aoi), "--year", "2024", "--n-points", str(N_POINTS),
                  "--report", str(report_path)])
    assert json.loads(report_path.read_text(encoding="utf-8"))["report"] == "holdout_evaluation"
    assert report_path.with_suffix(".md").read_text(encoding="utf-8").startswith("# Holdout evaluation")


def test_warnings_name_absent_and_unscored_and_low_support_classes():
    available_aoi = {"tree_cover": 900, "herbaceous_wetland": 40, "cropland": 0}
    available_train = {"tree_cover": 900, "herbaceous_wetland": 0, "cropland": 0}
    available_holdout = {"tree_cover": 300, "herbaceous_wetland": 40, "cropland": 0}
    natural = {
        "points_requested": 100,
        "dropped_incomplete_satellite_features": 0,
        "per_class": {"tree_cover": {"support": 90}, "herbaceous_wetland": {"support": 2}},
    }
    notes = holdout._holdout_warnings(available_aoi, available_train, available_holdout, natural, 5)
    assert any("herbaceous_wetland is absent from the training area" in n for n in notes)
    assert any("herbaceous_wetland has fewer than 5 reference points" in n for n in notes)
    assert not any("cropland" in n for n in notes)   # absent everywhere: nothing to report


def test_warnings_flag_many_incomplete_natural_points():
    natural = {"points_requested": 100, "dropped_incomplete_satellite_features": 30, "per_class": {}}
    notes = holdout._holdout_warnings({"tree_cover": 1}, {"tree_cover": 1}, {"tree_cover": 1}, natural, 5)
    assert any("More than 20%" in n for n in notes)


def test_a_version_one_model_is_refused_with_a_retrain_message(tmp_path):
    """Models trained before the class-share weights used equal priors; they must not load silently."""
    import joblib
    from carbonscope_ml.errors import ModelFormatError
    from carbonscope_ml.landcover.predict import load_bundle
    from carbonscope_ml.landcover.features import FEATURE_NAMES

    old = tmp_path / "old.joblib"
    joblib.dump({"format_version": 1, "model": None, "feature_names": list(FEATURE_NAMES),
                 "classes": []}, old)
    with pytest.raises(ModelFormatError, match="Retrain the model"):
        load_bundle(old)
