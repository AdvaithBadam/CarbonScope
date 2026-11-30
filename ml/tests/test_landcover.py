import joblib
import numpy as np
import pytest

from carbonscope_ml import config

from carbonscope_ml.errors import (
    FeatureMismatchError,
    ModelFormatError,
    ModelNotAvailableError,
    ParcelValidationError,
    TrainingDataError,
)
from carbonscope_ml.landcover import classify_parcel
from carbonscope_ml.landcover.classes import WORLDCOVER_CLASSES
from carbonscope_ml.landcover.evaluate import evaluate
from carbonscope_ml.landcover.features import FEATURE_NAMES
from carbonscope_ml.landcover.predict import (
    class_fractions,
    load_bundle,
    metadata_path_for,
    predict_points,
    save_bundle,
)
from carbonscope_ml.landcover.train import train_model, validate_training_data
from helpers import PARCEL, synthetic_training


def test_worldcover_classes_cover_all_codes():
    assert set(WORLDCOVER_CLASSES) == {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}


def test_train_and_evaluate_on_separable_data():
    X, y = synthetic_training()
    model = train_model(X, y)
    scores = evaluate(model, X, y)
    assert scores["macro_f1"] > 0.95
    assert scores["accuracy"] > 0.95
    assert scores["n_points"] == len(y)
    assert set(scores["per_class"]) == {"tree_cover", "cropland", "permanent_water"}
    assert scores["per_class"]["tree_cover"]["support"] == 40


def test_training_skips_rows_with_missing_values_but_keeps_the_rest():
    X, y = synthetic_training()
    X[0, 0] = np.nan
    cleaned_X, cleaned_y, counts = validate_training_data(X, y)
    assert len(cleaned_y) == len(y) - 1
    assert counts["tree_cover"] == 39


@pytest.mark.parametrize("X, y, message", [
    (np.empty((0, 8)), np.array([]), "No training samples"),
    (np.ones((4, 3)), np.array(["tree_cover"] * 4), "must have 8 columns"),
    (np.ones((4, 8)), np.array(["tree_cover"] * 3), "differ"),
    (np.ones((4, 8)), np.array(["forest"] * 4), "Unknown land-cover labels: forest"),
    (np.full((4, 8), np.nan), np.array(["tree_cover"] * 4), "complete satellite features"),
    (np.ones((6, 8)), np.array(["tree_cover"] * 6), "at least 2 land-cover classes"),
    (np.ones((8, 8)), np.array(["tree_cover"] * 4 + ["cropland"] * 4), None),
])
def test_bad_training_data_is_rejected(X, y, message):
    if message is None:
        # 4 samples per class is below the minimum of 5
        with pytest.raises(TrainingDataError, match="Too few samples per class"):
            train_model(X, y)
        return
    with pytest.raises(TrainingDataError, match=message):
        train_model(X, y)


def test_save_and_load_bundle_round_trip(tmp_path):
    X, y = synthetic_training()
    model = train_model(X, y)
    path = save_bundle(model, {"trained_at": "now", "evaluation": {"macro_f1": 0.9}}, tmp_path / "rf.joblib")

    bundle = load_bundle(path)
    assert bundle["feature_names"] == FEATURE_NAMES
    assert bundle["classes"] == sorted(set(y))
    assert bundle["metadata"]["evaluation"]["macro_f1"] == 0.9
    assert list(predict_points(bundle, X[:5])) == list(model.predict(X[:5]))


def test_metadata_json_is_written_next_to_the_model(tmp_path):
    X, y = synthetic_training()
    path = save_bundle(train_model(X, y), {"trained_at": "now"}, tmp_path / "rf.joblib")
    sidecar = metadata_path_for(path)
    assert sidecar.name == "rf.metadata.json"
    assert sidecar.exists()
    assert '"feature_names"' in sidecar.read_text(encoding="utf-8")


def test_load_missing_model_raises_model_not_available(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="Train the model first"):
        load_bundle(tmp_path / "does_not_exist.joblib")


def test_load_corrupt_model_raises_model_format_error(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a model")
    with pytest.raises(ModelFormatError):
        load_bundle(bad)


def test_load_bundle_without_model_key_is_rejected(tmp_path):
    path = tmp_path / "plain.joblib"
    joblib.dump({"something": "else"}, path)
    with pytest.raises(ModelFormatError):
        load_bundle(path)


def test_load_model_trained_with_other_features_is_rejected(tmp_path):
    X, y = synthetic_training()
    model = train_model(X, y)
    path = tmp_path / "other.joblib"
    joblib.dump({
        "format_version": config.MODEL_FORMAT_VERSION,
        "model": model,
        "feature_names": list(reversed(FEATURE_NAMES)),
        "classes": sorted(set(y)),
        "metadata": {},
    }, path)
    with pytest.raises(FeatureMismatchError, match="different features"):
        load_bundle(path)


def test_predict_marks_points_with_missing_features_as_none(tmp_path):
    X, y = synthetic_training()
    bundle = load_bundle(save_bundle(train_model(X, y), {}, tmp_path / "m.joblib"))
    test_X = np.vstack([X[:2], np.full((1, 8), np.nan)])
    labels = predict_points(bundle, test_X)
    assert labels[2] is None
    assert labels[0] in {"tree_cover", "cropland", "permanent_water"}


def test_predict_rejects_wrong_number_of_features(tmp_path):
    X, y = synthetic_training()
    bundle = load_bundle(save_bundle(train_model(X, y), {}, tmp_path / "m.joblib"))
    with pytest.raises(FeatureMismatchError):
        predict_points(bundle, np.ones((2, 5)))


def test_predict_on_no_rows_returns_empty_list(tmp_path):
    X, y = synthetic_training()
    bundle = load_bundle(save_bundle(train_model(X, y), {}, tmp_path / "m.joblib"))
    assert predict_points(bundle, np.empty((0, 8))) == []


def test_evaluate_refuses_when_no_rows_are_complete():
    X, y = synthetic_training()
    model = train_model(X, y)
    with pytest.raises(TrainingDataError, match="complete satellite features"):
        evaluate(model, np.full(X.shape, np.nan), y)


def test_class_fractions_sum_to_one():
    fractions = class_fractions(["tree_cover", "tree_cover", "cropland", None])
    assert fractions == {"tree_cover": 0.6667, "cropland": 0.3333}


def test_class_fractions_empty_when_no_valid_points():
    assert class_fractions([None, None]) == {}


def test_classify_parcel_fails_fast_without_model(fake_sentinel, tmp_path):
    with pytest.raises(ModelNotAvailableError):
        classify_parcel(PARCEL, model_path=tmp_path / "missing.joblib")
    assert fake_sentinel.sample_calls == 0


def test_classify_parcel_returns_fractions_and_trends(fake_sentinel, trained_model_file):
    result = classify_parcel(PARCEL, year=2024, n_points=40, model_path=trained_model_file)
    assert result["landcover"]["points_used"] == 40
    assert sum(result["landcover"]["fractions"].values()) == pytest.approx(1.0, abs=0.01)
    assert result["trends"]["ndvi"] in {"increasing", "stable", "decreasing"}
    assert result["model"]["classes"]


def test_classify_parcel_uses_same_features_as_training(fake_sentinel, trained_model_file):
    # The fake land types are the same as the training data, so the tree-dominated parcel is classified as trees.
    fake_sentinel.class_for_point = lambda i, n: "tree_cover"
    result = classify_parcel(PARCEL, n_points=30, model_path=trained_model_file)
    assert result["landcover"]["fractions"] == {"tree_cover": 1.0}
