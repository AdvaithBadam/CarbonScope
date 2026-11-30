import numpy as np
import pytest

from carbonscope_ml.landcover import screen_land
from carbonscope_ml.landcover.classes import WORLDCOVER_CLASSES
from carbonscope_ml.landcover.evaluate import evaluate
from carbonscope_ml.landcover.predict import class_fractions, load_model, predict_points
from carbonscope_ml.landcover.train import save_model, train_model


def _synthetic_data(seed=0, per_class=40):
    """Three fake land types with clearly different 8-number features."""
    rng = np.random.default_rng(seed)
    centers = {
        "tree_cover": [0.7, 0.5, 0.8, 0.0, -0.4, -0.5, -0.3, 0.0],
        "cropland": [0.4, 0.2, 0.5, 0.01, -0.2, -0.3, -0.1, 0.0],
        "permanent_water": [0.0, -0.2, 0.1, 0.0, 0.5, 0.3, 0.7, 0.0],
    }
    X, y = [], []
    for name, center in centers.items():
        X.append(np.array(center) + rng.normal(0, 0.02, size=(per_class, 8)))
        y += [name] * per_class
    return np.vstack(X), np.array(y)


def test_worldcover_classes_cover_all_codes():
    assert set(WORLDCOVER_CLASSES) == {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}


def test_train_and_evaluate_on_separable_data():
    X, y = _synthetic_data()
    model = train_model(X, y)
    scores = evaluate(model, X, y)
    assert scores["macro_f1"] > 0.95
    assert scores["accuracy"] > 0.95
    assert scores["n_points"] == len(y)


def test_train_skips_rows_with_missing_values():
    X, y = _synthetic_data()
    X[0, 0] = np.nan
    model = train_model(X, y)
    assert model is not None


def test_save_and_load_round_trip(tmp_path):
    X, y = _synthetic_data()
    model = train_model(X, y)
    path = save_model(model, tmp_path / "rf.joblib")
    loaded = load_model(path)
    assert list(loaded.predict(X[:5])) == list(model.predict(X[:5]))


def test_load_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train the model first"):
        load_model(tmp_path / "does_not_exist.joblib")


def test_predict_points_marks_missing_rows_as_none():
    X, y = _synthetic_data()
    model = train_model(X, y)
    test_X = np.vstack([X[:2], np.full((1, 8), np.nan)])
    labels = predict_points(model, test_X)
    assert labels[2] is None
    assert labels[0] in {"tree_cover", "cropland", "permanent_water"}


def test_class_fractions_sum_to_one():
    fractions = class_fractions(["tree_cover", "tree_cover", "cropland", None])
    assert fractions == {"tree_cover": 0.6667, "cropland": 0.3333}


def test_class_fractions_empty_when_no_valid_points():
    assert class_fractions([None, None]) == {}


def test_screen_land_fails_fast_without_model(tmp_path):
    # No Earth Engine call should happen if the model file is missing.
    geojson = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [75.7, 13.3]}}
    with pytest.raises(FileNotFoundError):
        screen_land(geojson, model_path=tmp_path / "missing.joblib")
