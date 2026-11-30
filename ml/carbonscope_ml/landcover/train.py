"""Train the Random Forest land-cover model and save it to disk."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def build_model(random_state=42):
    """A small, beginner-friendly Random Forest.

    class_weight="balanced" helps when some land types have few points.
    """
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
    )


def clean_rows(X, y=None):
    """Drop rows that contain NaN (points with missing satellite data)."""
    X = np.asarray(X, dtype=float)
    mask = ~np.isnan(X).any(axis=1)
    if y is None:
        return X[mask], mask
    return X[mask], np.asarray(y)[mask]


def train_model(X, y, random_state=42):
    """Fit the model. X: (n_points, 8) features. y: class names (strings)."""
    X_clean, y_clean = clean_rows(X, y)
    if len(X_clean) == 0:
        raise ValueError("No training rows left after removing missing values.")
    model = build_model(random_state)
    model.fit(X_clean, y_clean)
    return model


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path
