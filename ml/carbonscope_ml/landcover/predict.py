"""Save, load and use the trained land-cover model.

A saved model is a "bundle" (a dict) written with joblib:
    format_version  int
    model           the fitted RandomForestClassifier
    feature_names   the 8 feature names, in the order the model expects
    classes         the land-cover class names the model can output
    metadata        training details (dates, data sources, evaluation, counts)

A JSON copy of the metadata is written next to it (landcover_rf.metadata.json) so it can be read without loading the model.
"""

import json
import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .. import config
from ..errors import FeatureMismatchError, ModelFormatError, ModelNotAvailableError
from .features import FEATURE_NAMES

# Default: ml/models/landcover_rf.joblib next to the source code.
# A regular (non-editable) install has no ml/ folder, so the backend can set the
# CARBONSCOPE_MODEL_PATH environment variable to the trained model file instead.
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL_PATH = Path(os.environ.get("CARBONSCOPE_MODEL_PATH") or (DEFAULT_MODEL_DIR / "landcover_rf.joblib"))


def metadata_path_for(model_path):
    return Path(model_path).with_suffix(".metadata.json")


def _json_safe(value):
    """Convert numpy types and tuples into plain JSON types."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_bundle(model, metadata, model_path=DEFAULT_MODEL_PATH):
    """Save the model with its feature names, classes and metadata. Returns the model path."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    classes = [str(c) for c in model.classes_]
    bundle = {
        "format_version": config.MODEL_FORMAT_VERSION,
        "model": model,
        "feature_names": list(FEATURE_NAMES),
        "classes": classes,
        "metadata": _json_safe(metadata),
    }
    joblib.dump(bundle, model_path)
    metadata_path_for(model_path).write_text(
        json.dumps(_json_safe({**metadata, "feature_names": list(FEATURE_NAMES), "classes": classes}),
                   indent=2),
        encoding="utf-8",
    )
    return model_path


LEGACY_MODEL_NOTE = (
    "This land-cover model is an older format (format 1) trained with equal class priors. "
    "Its parcel shares can over-report rare classes. Retrain it with the current training command."
)


def _check_legacy_estimator(bundle, model_path):
    """A format-1 bundle is accepted only if its estimator matches the current feature and class layout."""
    model = bundle["model"]
    if not isinstance(model, RandomForestClassifier):
        raise ModelFormatError(f"{model_path} does not contain a Random Forest model. Retrain the model.")
    if getattr(model, "n_features_in_", None) != len(FEATURE_NAMES):
        raise FeatureMismatchError(
            "The legacy model was trained with a different number of features. Retrain the model."
        )
    if [str(c) for c in model.classes_] != [str(c) for c in bundle.get("classes", [])]:
        raise ModelFormatError("The legacy model's class list does not match its estimator. Retrain the model.")


def describe_model(bundle):
    """What a result should say about the model that produced it."""
    version = bundle.get("format_version")
    legacy = version != config.MODEL_FORMAT_VERSION
    weighting = (
        "equal class priors (format 1, trained before class-share weights)" if legacy
        else "class-share sample weights (format 2)"
    )
    return {"format_version": version, "legacy": legacy, "weighting": weighting}


def load_bundle(model_path=DEFAULT_MODEL_PATH):
    """Load a saved bundle. Raises ModelNotAvailableError, ModelFormatError or FeatureMismatchError."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelNotAvailableError(
            f"No trained land-cover model at {model_path}. Train the model first (see ml/README.md)."
        )
    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        raise ModelFormatError(f"The model file at {model_path} could not be read.") from exc

    if not isinstance(bundle, dict) or "model" not in bundle or "feature_names" not in bundle:
        raise ModelFormatError(f"{model_path} is not a CarbonScope land-cover model bundle.")
    version = bundle.get("format_version")
    if version != config.MODEL_FORMAT_VERSION and version not in config.LEGACY_MODEL_FORMAT_VERSIONS:
        raise ModelFormatError(
            f"Unsupported model format version {version}; "
            f"expected {config.MODEL_FORMAT_VERSION}. Retrain the model."
        )
    if list(bundle["feature_names"]) != list(FEATURE_NAMES):
        raise FeatureMismatchError(
            "The model was trained with different features than this code. Retrain the model."
        )
    if version != config.MODEL_FORMAT_VERSION:
        _check_legacy_estimator(bundle, model_path)
    return bundle


def predict_points(bundle, X):
    """One class name per point. None where a point has missing features."""
    if list(bundle["feature_names"]) != list(FEATURE_NAMES):
        raise FeatureMismatchError("Feature names do not match the model.")
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return []
    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
        raise FeatureMismatchError(f"Expected rows with {len(FEATURE_NAMES)} features.")

    labels = [None] * len(X)
    mask = ~np.isnan(X).any(axis=1)
    if mask.any():
        predicted = bundle["model"].predict(X[mask])
        for i, label in zip(np.flatnonzero(mask), predicted):
            labels[i] = str(label)
    return labels


def class_fractions(labels):
    """Share of valid points in each class, e.g. {"tree_cover": 0.4, ...}. Largest first."""
    valid = [label for label in labels if label is not None]
    if not valid:
        return {}
    counts = Counter(valid)
    total = len(valid)
    return {name: round(count / total, 4) for name, count in counts.most_common()}
