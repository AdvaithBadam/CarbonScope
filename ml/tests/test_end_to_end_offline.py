"""Offline end-to-end checks: training, saving, loading, screening and the command line.

Earth Engine is replaced by the fake_sentinel fixture, so these tests run without credentials.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from carbonscope_ml import screen_land
from carbonscope_ml.landcover import pipeline
from carbonscope_ml.landcover.features import FEATURE_NAMES
from carbonscope_ml.landcover.predict import load_bundle, metadata_path_for
from helpers import PARCEL, STUDY_AREA

ML_DIR = Path(__file__).resolve().parents[1]


def test_train_save_load_and_screen_work_together(fake_sentinel, tmp_path):
    model_file = tmp_path / "nested" / "landcover_rf.joblib"

    report = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=model_file)

    assert report["model_path"] == str(model_file)
    assert model_file.exists()
    assert metadata_path_for(model_file).exists()

    bundle = load_bundle(model_file)
    assert bundle["feature_names"] == list(FEATURE_NAMES)

    result = screen_land(PARCEL, n_points=40, model_path=model_file)
    assert result["status"] == "ok"
    assert set(result["landcover"]["fractions"]) <= set(bundle["classes"])
    assert result["meta"]["model"]["classes"] == bundle["classes"]
    assert result["traffic_light"] == result["scoring"]["traffic_light"]
    assert result["feedback"]["text"]


def test_output_contract_matches_the_readme(fake_sentinel, trained_model_file):
    """If this fails, the response changed: update the Output section of ml/README.md too."""
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)

    assert set(result) == {
        "status", "service_version", "parcel", "data_quality", "landcover", "trends", "rules",
        "scoring", "traffic_light", "screening", "limitations", "disclaimers", "meta", "feedback",
    }
    assert set(result["landcover"]) == {"fractions", "points_used", "points_requested", "source"}
    assert set(result["rules"]) == {
        "overall", "passes_implemented_checks", "passed_checks", "failed_checks", "review_checks",
        "unresolved_checks", "checks", "missing_requirements", "methodology_references", "limitations",
    }
    assert set(result["scoring"]) == {
        "traffic_light", "label", "score", "summary", "reasons", "basis", "provisional", "green_means",
    }
    assert set(result["feedback"]) == {"summary", "sections", "text"}


def test_cli_creates_the_report_folder(fake_sentinel, tmp_path, capsys):
    aoi = tmp_path / "area.geojson"
    aoi.write_text(json.dumps(STUDY_AREA), encoding="utf-8")
    report = tmp_path / "new" / "folder" / "report.json"
    model = tmp_path / "models" / "m.joblib"

    pipeline.main(["--aoi", str(aoi), "--n-points", "40", "--model", str(model), "--report", str(report)])

    assert report.exists()
    assert json.loads(report.read_text(encoding="utf-8"))["model_path"] == str(model)
    assert model.exists()


def test_cli_stops_with_a_clear_message_for_a_missing_checked_csv(fake_sentinel, tmp_path):
    aoi = tmp_path / "area.geojson"
    aoi.write_text(json.dumps(STUDY_AREA), encoding="utf-8")

    with pytest.raises(SystemExit):
        pipeline.main(["--aoi", str(aoi), "--checked", str(tmp_path / "missing.csv"),
                       "--model", str(tmp_path / "m.joblib")])


def test_model_path_can_be_set_by_environment_variable(tmp_path):
    target = tmp_path / "custom" / "model.joblib"
    env = {**os.environ, "CARBONSCOPE_MODEL_PATH": str(target)}

    out = subprocess.run(
        [sys.executable, "-c",
         "from carbonscope_ml.landcover.predict import DEFAULT_MODEL_PATH; print(DEFAULT_MODEL_PATH)"],
        cwd=ML_DIR, env=env, capture_output=True, text=True, check=True,
    )

    assert out.stdout.strip() == str(target)
