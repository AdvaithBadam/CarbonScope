"""Load the saved model and classify points."""

from collections import Counter
from pathlib import Path

import joblib
import numpy as np

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "landcover_rf.joblib"


def load_model(path=DEFAULT_MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Train the model first (see ml/README.md)."
        )
    return joblib.load(path)


def predict_points(model, X):
    """One class name per point. None where the point has missing features."""
    X = np.asarray(X, dtype=float)
    labels = [None] * len(X)
    mask = ~np.isnan(X).any(axis=1)
    if mask.any():
        predicted = model.predict(X[mask])
        idx = np.flatnonzero(mask)
        for i, label in zip(idx, predicted):
            labels[i] = str(label)
    return labels


def class_fractions(labels):
    """Share of valid points in each class, e.g. {"tree_cover": 0.4, ...}."""
    valid = [label for label in labels if label is not None]
    if not valid:
        return {}
    counts = Counter(valid)
    total = len(valid)
    return {name: round(count / total, 4) for name, count in counts.most_common()}
