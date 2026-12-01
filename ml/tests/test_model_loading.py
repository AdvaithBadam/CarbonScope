"""Loading saved land-cover models: current format 2, legacy format 1, and the saved model file.

Format 1 models were trained with equal class priors. They load after an estimator check, and
every result built from them says so. These tests use small forests built in the test itself.
"""

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from carbonscope_ml import config, screen_land
from carbonscope_ml.errors import FeatureMismatchError, ModelFormatError
from carbonscope_ml.landcover.features import FEATURE_NAMES
from carbonscope_ml.landcover.predict import (
    DEFAULT_MODEL_PATH,
    LEGACY_MODEL_NOTE,
    describe_model,
    load_bundle,
    predict_points,
)
from helpers import PARCEL

CLASSES = ["bare_sparse", "tree_cover", "permanent_water"]


def _forest(n_features=len(FEATURE_NAMES), classes=CLASSES, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(60, n_features))
    y = [classes[i % len(classes)] for i in range(60)]
    return RandomForestClassifier(n_estimators=10, random_state=seed).fit(X, y)


def _write(path, version, model, classes=None, feature_names=None):
    joblib.dump({
        "format_version": version,
        "model": model,
        "feature_names": list(FEATURE_NAMES) if feature_names is None else feature_names,
        "classes": list(model.classes_) if classes is None and model is not None else (classes or []),
        "metadata": {"trained_at": "2026-11-30T16:30:01+00:00", "class_counts": {"tree_cover": 20}},
    }, path)
    return path


def test_a_version_one_bundle_loads_and_is_marked_legacy(tmp_path):
    path = _write(tmp_path / "v1.joblib", 1, _forest())
    bundle = load_bundle(path)
    info = describe_model(bundle)
    assert info["legacy"] is True
    assert info["format_version"] == 1
    assert "equal class priors" in info["weighting"]
    labels = predict_points(bundle, np.random.default_rng(1).normal(size=(5, len(FEATURE_NAMES))))
    assert len(labels) == 5 and set(labels) <= set(CLASSES)


def test_a_current_bundle_is_not_marked_legacy(tmp_path):
    path = _write(tmp_path / "v2.joblib", config.MODEL_FORMAT_VERSION, _forest())
    info = describe_model(load_bundle(path))
    assert info["legacy"] is False
    assert info["format_version"] == config.MODEL_FORMAT_VERSION


def test_a_version_one_bundle_with_a_different_class_list_is_refused(tmp_path):
    path = _write(tmp_path / "bad.joblib", 1, _forest(), classes=["x", "y"])
    with pytest.raises(ModelFormatError, match="class list"):
        load_bundle(path)


def test_a_version_one_bundle_with_a_different_feature_count_is_refused(tmp_path):
    path = _write(tmp_path / "bad.joblib", 1, _forest(n_features=5))
    with pytest.raises(FeatureMismatchError):
        load_bundle(path)


def test_a_version_one_bundle_without_a_forest_is_refused(tmp_path):
    path = _write(tmp_path / "bad.joblib", 1, None, classes=CLASSES)
    with pytest.raises(ModelFormatError, match="Random Forest"):
        load_bundle(path)


def test_an_unknown_format_version_is_refused(tmp_path):
    path = _write(tmp_path / "future.joblib", 3, _forest())
    with pytest.raises(ModelFormatError, match="Unsupported model format version 3"):
        load_bundle(path)


def test_screen_land_marks_a_legacy_model_in_the_result(fake_sentinel, trained_model_file, tmp_path):
    bundle = joblib.load(trained_model_file)
    bundle["format_version"] = 1
    legacy = tmp_path / "legacy.joblib"
    joblib.dump(bundle, legacy)

    result = screen_land(PARCEL, n_points=40, model_path=legacy)

    assert result["meta"]["model"]["legacy"] is True
    assert result["meta"]["model"]["format_version"] == 1
    assert LEGACY_MODEL_NOTE in result["limitations"]
    assert "retrain" in LEGACY_MODEL_NOTE.lower()


def test_screen_land_does_not_mark_a_current_model_as_legacy(fake_sentinel, trained_model_file):
    result = screen_land(PARCEL, n_points=40, model_path=trained_model_file)
    assert result["meta"]["model"]["legacy"] is False
    assert LEGACY_MODEL_NOTE not in result["limitations"]


def test_the_saved_model_file_loads_and_predicts():
    """Runs against ml/models/landcover_rf.joblib when it exists (it is not in git)."""
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip(f"No saved model at {DEFAULT_MODEL_PATH}; train it first (see ml/README.md)")
    bundle = load_bundle(DEFAULT_MODEL_PATH)
    labels = predict_points(bundle, np.random.default_rng(2).normal(size=(20, len(FEATURE_NAMES))))
    assert len(labels) == 20
    assert set(labels) <= set(bundle["classes"])


def test_screen_land_runs_with_the_saved_model_file_offline(fake_sentinel):
    """Plumbing check with simulated satellite values: the saved model, the real code path."""
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip(f"No saved model at {DEFAULT_MODEL_PATH}; train it first (see ml/README.md)")
    result = screen_land(PARCEL, n_points=40)
    assert result["status"] in ("ok", "no_satellite_data")
    assert result["meta"]["model"]["format_version"] in (1, config.MODEL_FORMAT_VERSION)
    assert result["meta"]["model"]["legacy"] == (result["meta"]["model"]["format_version"] != config.MODEL_FORMAT_VERSION)
    if result["landcover"]["fractions"]:
        assert abs(sum(result["landcover"]["fractions"].values()) - 1.0) < 1e-3
