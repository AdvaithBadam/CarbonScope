"""Class-balanced training sampling: quotas, no duplicates, absent classes, clear counts.

The real stratified_sample is tested with a mocked `ee` module; the pipeline is tested with the
offline fake. Nothing here needs Earth Engine access.
"""

import json
from unittest import mock

import numpy as np
import pytest

from carbonscope_ml import config
from carbonscope_ml.errors import EarthEngineError, TrainingDataError
from carbonscope_ml.landcover import pipeline, sentinel
from carbonscope_ml.landcover.classes import WORLDCOVER_CLASSES
from carbonscope_ml.landcover.diagnostics import class_table, format_class_table
from carbonscope_ml.landcover.train import validate_training_data
from carbonscope_ml.screening import screen_land
from helpers import PARCEL, STUDY_AREA

ALL_CLASSES = list(WORLDCOVER_CLASSES.values())


@pytest.fixture
def fake_ee(monkeypatch):
    sentinel._initialised = False
    ee = mock.MagicMock(name="ee")
    monkeypatch.setattr(sentinel, "get_ee", lambda: ee)
    return ee


def _sample_call(fake_ee):
    """The mock stratifiedSample call, reached through the WorldCover ImageCollection chain."""
    band = fake_ee.ImageCollection.return_value.filterBounds.return_value.mosaic.return_value.select.return_value
    return band.stratifiedSample


def _feature(lon, lat, code):
    return {"geometry": {"coordinates": [lon, lat]}, "properties": {"Map": code}}


# --- quotas and the minimum -------------------------------------------------------------------

def test_points_per_class_share_the_request_across_all_classes():
    assert pipeline.samples_per_class(500) == 45      # 500 // 11
    assert pipeline.samples_per_class(1000) == 90


def test_points_per_class_never_drop_below_the_minimum():
    assert pipeline.samples_per_class(40) == config.MIN_POINTS_PER_CLASS
    assert pipeline.samples_per_class(1) == config.MIN_POINTS_PER_CLASS


def test_minimum_points_per_class_is_still_five():
    assert config.MIN_POINTS_PER_CLASS == 5


def test_a_class_below_the_minimum_is_still_refused():
    X = np.random.default_rng(0).normal(size=(8, 8))
    y = ["herbaceous_wetland"] + ["tree_cover"] * 7
    with pytest.raises(TrainingDataError, match=r"Too few samples per class \(minimum 5\): herbaceous_wetland \(1\)"):
        validate_training_data(X, y)


# --- the real Earth Engine call (mocked) ------------------------------------------------------

def test_stratified_sample_asks_for_the_same_count_in_every_class(fake_ee):
    sample = _sample_call(fake_ee)
    sample.return_value.getInfo.return_value = {"features": []}
    sentinel.stratified_sample(STUDY_AREA, points_per_class=5, seed=42)

    kwargs = sample.call_args.kwargs
    assert kwargs["numPoints"] == 5
    assert kwargs["classBand"] == "Map"
    assert kwargs["classValues"] == list(WORLDCOVER_CLASSES)
    assert kwargs["classPoints"] == [5] * len(WORLDCOVER_CLASSES)
    assert kwargs["dropNulls"] is True
    assert kwargs["geometries"] is True
    assert kwargs["seed"] == 42


def test_stratified_sample_uses_the_worldcover_collection_not_a_single_image(fake_ee):
    _sample_call(fake_ee).return_value.getInfo.return_value = {"features": []}
    sentinel.stratified_sample(STUDY_AREA, points_per_class=5)
    fake_ee.ImageCollection.assert_called_with(config.WORLDCOVER_COLLECTION)
    fake_ee.Image.assert_not_called()


def test_stratified_sample_returns_lon_lat_and_class_names(fake_ee):
    _sample_call(fake_ee).return_value.getInfo.return_value = {"features": [
        _feature(75.6, 13.3, 10),
        _feature(75.61, 13.31, 80),
    ]}
    points, labels = sentinel.stratified_sample(STUDY_AREA, points_per_class=5)
    assert points == [(75.6, 13.3), (75.61, 13.31)]
    assert labels == ["tree_cover", "permanent_water"]


def test_stratified_sample_drops_codes_it_does_not_know(fake_ee):
    _sample_call(fake_ee).return_value.getInfo.return_value = {"features": [
        _feature(75.6, 13.3, 10),
        _feature(75.61, 13.31, 255),   # WorldCover no-data
    ]}
    points, labels = sentinel.stratified_sample(STUDY_AREA, points_per_class=5)
    assert labels == ["tree_cover"]
    assert len(points) == 1


def test_stratified_sample_never_keeps_the_same_pixel_twice(fake_ee):
    _sample_call(fake_ee).return_value.getInfo.return_value = {"features": [
        _feature(75.6, 13.3, 10),
        _feature(75.6, 13.3, 10),
        _feature(75.61, 13.3, 40),
    ]}
    points, labels = sentinel.stratified_sample(STUDY_AREA, points_per_class=5)
    assert len(points) == len(set(points)) == 2
    assert labels == ["tree_cover", "cropland"]


def test_stratified_sample_wraps_earth_engine_errors(fake_ee):
    _sample_call(fake_ee).side_effect = RuntimeError("quota exceeded")
    with pytest.raises(EarthEngineError, match="Stratified sampling of land-cover classes failed"):
        sentinel.stratified_sample(STUDY_AREA, points_per_class=5)


# --- the per-class table ----------------------------------------------------------------------

def test_class_table_has_one_row_per_worldcover_class_with_status():
    rows = class_table(5, ["tree_cover"] * 5 + ["cropland"] * 2, ["tree_cover"] * 5 + ["cropland"] * 2)
    by_name = {row["class"]: row for row in rows}
    assert [row["class"] for row in rows] == ALL_CLASSES
    assert by_name["tree_cover"]["status"] == "ok"
    assert by_name["cropland"]["status"] == "too_few"
    assert by_name["cropland"]["sampled"] == 2
    assert by_name["moss_lichen"]["status"] == "absent"
    assert by_name["moss_lichen"]["requested"] == 5


def test_class_table_counts_only_complete_rows_as_usable():
    rows = class_table(5, ["tree_cover"] * 5, ["tree_cover"] * 3)
    row = {r["class"]: r for r in rows}["tree_cover"]
    assert row["sampled"] == 5
    assert row["complete_features"] == 3
    assert row["status"] == "too_few"


def test_format_class_table_states_the_reason_for_each_status():
    text = format_class_table(class_table(5, ["tree_cover"] * 5 + ["cropland"] * 2,
                                          ["tree_cover"] * 5 + ["cropland"] * 2))
    assert "Land-cover sample counts (requested per class: 5, minimum usable per class: 5):" in text
    assert "tree_cover: sampled 5, complete features 5, ok" in text
    assert "cropland: sampled 2, complete features 2, too_few" in text
    assert "too few usable points" in text
    assert "moss_lichen: sampled 0, complete features 0, absent" in text
    assert "no pixels of this class in the study area" in text


# --- pipeline behaviour (offline fake) --------------------------------------------------------

def test_absent_classes_are_reported_and_left_out_of_training(fake_sentinel, tmp_path):
    report = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")

    table = {row["class"]: row for row in report["class_sample_counts"]}
    assert set(table) == set(ALL_CLASSES)
    assert table["tree_cover"] == {"class": "tree_cover", "requested": 5, "sampled": 5,
                                   "complete_features": 5, "available_pixels": 140,
                                   "short": False, "status": "ok"}
    assert table["cropland"]["status"] == "absent"
    assert table["cropland"]["available_pixels"] == 0
    assert "cropland" in report["classes_absent_from_study_area"]
    assert "tree_cover" not in report["classes_absent_from_study_area"]
    assert len(report["classes_absent_from_study_area"]) == len(ALL_CLASSES) - 2


def test_metadata_records_the_stratified_sampling_settings(fake_sentinel, tmp_path):
    report = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")
    assert report["sampling"]["method"].startswith("stratified by WorldCover class")
    assert report["sampling"]["points_per_class_requested"] == 5
    assert report["sampling"]["seed"] == config.RANDOM_STATE
    json.dumps(report["class_sample_counts"])   # must stay JSON-serialisable


def test_too_few_usable_points_stops_training_and_shows_the_table(fake_sentinel, tmp_path):
    fake_sentinel.worldcover_for_point = lambda i, n: "cropland" if i < 3 else "tree_cover"
    model = tmp_path / "m.joblib"
    with pytest.raises(TrainingDataError) as exc:
        pipeline.run_pipeline(STUDY_AREA, n_points=30, model_path=model)
    message = str(exc.value)
    assert "Too few samples per class (minimum 5): cropland (3)" in message
    assert "cropland: available 3 pixels, sampled 3, complete features 3, too_few" in message
    assert "tree_cover: available 197 pixels, sampled 5, complete features 5, ok" in message
    assert not model.exists()


def test_diagnose_prints_the_per_class_counts(fake_sentinel, tmp_path, capsys):
    aoi = tmp_path / "area.geojson"
    aoi.write_text(json.dumps(STUDY_AREA), encoding="utf-8")
    pipeline.main(["--aoi", str(aoi), "--n-points", "40", "--diagnose"])
    out = capsys.readouterr().out
    assert "Land-cover sample counts" in out
    assert "tree_cover: available 140 pixels, sampled 5, complete features 5, ok" in out
    assert "cropland: available 0 pixels, sampled 0, complete features 0, absent" in out


def test_parcel_screening_still_uses_uniform_random_points(fake_sentinel, trained_model_file):
    screen_land(PARCEL, n_points=20, model_path=trained_model_file)
    assert fake_sentinel.sample_calls == 1
    assert fake_sentinel.stratified_calls == 0


# --- exact pixel counts and shortfall -----------------------------------------------------------

def _histogram_mock(fake_ee, histogram):
    chain = fake_ee.ImageCollection.return_value.filterBounds.return_value.mosaic.return_value.select.return_value
    chain.reduceRegion.return_value.getInfo.return_value = histogram
    return chain.reduceRegion


def test_pixel_counts_read_the_histogram_for_every_class(fake_ee):
    _histogram_mock(fake_ee, {"Map": {"10": 4200, "90": 1, "40": 350.0}})
    counts = sentinel.worldcover_pixel_counts(STUDY_AREA)
    assert list(counts) == ALL_CLASSES
    assert counts["tree_cover"] == 4200
    assert counts["herbaceous_wetland"] == 1
    assert counts["cropland"] == 350
    assert counts["moss_lichen"] == 0


def test_pixel_counts_ask_for_every_pixel_not_a_sample(fake_ee):
    reduce = _histogram_mock(fake_ee, {"Map": {}})
    sentinel.worldcover_pixel_counts(STUDY_AREA)
    kwargs = reduce.call_args.kwargs
    assert kwargs["maxPixels"] == 10 ** 10
    assert kwargs["scale"] == config.SCALE_METERS
    fake_ee.Image.assert_not_called()


def test_pixel_counts_ignore_keys_that_are_not_numbers(fake_ee):
    _histogram_mock(fake_ee, {"Map": {"10": 7, "abc": 99}})
    assert sentinel.worldcover_pixel_counts(STUDY_AREA)["tree_cover"] == 7


def test_pixel_count_failure_is_wrapped(fake_ee):
    chain = fake_ee.ImageCollection.return_value.filterBounds.return_value.mosaic.return_value.select.return_value
    chain.reduceRegion.side_effect = RuntimeError("timeout")
    with pytest.raises(EarthEngineError, match="WorldCover pixel count failed"):
        sentinel.worldcover_pixel_counts(STUDY_AREA)


def test_a_class_with_pixels_but_a_short_sample_is_flagged():
    rows = class_table(45, ["tree_cover"] * 20, ["tree_cover"] * 20,
                       available={"tree_cover": 900, "herbaceous_wetland": 0})
    row = {r["class"]: r for r in rows}["tree_cover"]
    assert row["short"] is True
    assert row["status"] == "ok"


def test_a_class_with_every_available_pixel_sampled_is_not_short():
    rows = class_table(45, ["herbaceous_wetland"], ["herbaceous_wetland"],
                       available={"herbaceous_wetland": 1})
    row = {r["class"]: r for r in rows}["herbaceous_wetland"]
    assert row["short"] is False
    assert row["status"] == "too_few"
    assert row["available_pixels"] == 1


def test_zero_available_pixels_means_absent_even_without_a_sample():
    rows = class_table(45, [], [], available={name: 0 for name in ALL_CLASSES})
    assert {r["status"] for r in rows} == {"absent"}


def test_table_shows_the_available_count_when_it_is_known():
    rows = class_table(5, ["cropland"], ["cropland"], available={"cropland": 1})
    text = format_class_table(rows)
    assert "cropland: available 1 pixels, sampled 1, complete features 1, too_few" in text
    assert "sample returned fewer pixels" not in text


def test_warnings_name_an_absent_wetland_class_and_its_effect():
    rows = class_table(5, ["tree_cover"] * 5, ["tree_cover"] * 5,
                       available={"tree_cover": 900, "herbaceous_wetland": 0})
    notes = pipeline._warnings(rows)
    assert any("herbaceous_wetland is absent" in n and "wetland screening check" in n for n in notes)


def test_warnings_report_a_sampling_shortfall():
    rows = class_table(45, ["tree_cover"] * 20, ["tree_cover"] * 20,
                       available={"tree_cover": 900})
    notes = pipeline._warnings(rows)
    assert any("returned 20 points but the area has 900 pixels" in n for n in notes)


def test_run_pipeline_records_absent_wetland_in_the_report(fake_sentinel, tmp_path):
    report = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")
    assert any("herbaceous_wetland is absent" in n for n in report["warnings"])
    assert "herbaceous_wetland" in report["classes_absent_from_study_area"]
