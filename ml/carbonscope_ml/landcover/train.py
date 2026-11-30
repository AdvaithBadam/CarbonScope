"""Train the Random Forest land-cover model.

Saving and loading the model is in predict.py (save_bundle / load_bundle).
"""

from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .. import config
from ..errors import TrainingDataError
from .classes import WORLDCOVER_CLASSES
from .features import FEATURE_NAMES

VALID_LABELS = set(WORLDCOVER_CLASSES.values())


def build_model(random_state=config.RANDOM_STATE):
    """A small, beginner-friendly Random Forest.

    class_weight="balanced" helps when some land types have few points.
    """
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
    )


def validate_training_data(X, y, min_per_class=config.MIN_POINTS_PER_CLASS,
                           min_classes=config.MIN_CLASSES):
    """Check training data and drop rows with missing features.

    Raises TrainingDataError instead of training on empty, mislabelled or too-small data.
    Returns (X_clean, y_clean, class_counts).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=object)

    if X.size == 0 or y.size == 0:
        raise TrainingDataError("No training samples were provided.")
    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
        raise TrainingDataError(f"Training features must have {len(FEATURE_NAMES)} columns.")
    if X.shape[0] != y.shape[0]:
        raise TrainingDataError("The number of feature rows and labels differ.")

    unknown = sorted({str(label) for label in y} - VALID_LABELS)
    if unknown:
        raise TrainingDataError(f"Unknown land-cover labels: {', '.join(unknown)}")

    complete = ~np.isnan(X).any(axis=1)
    X, y = X[complete], y[complete]
    if y.size == 0:
        raise TrainingDataError("No training rows have complete satellite features.")

    counts = Counter(str(label) for label in y)
    if len(counts) < min_classes:
        raise TrainingDataError(
            f"Training needs at least {min_classes} land-cover classes; found {len(counts)}."
        )
    too_small = {name: n for name, n in counts.items() if n < min_per_class}
    if too_small:
        detail = ", ".join(f"{name} ({n})" for name, n in sorted(too_small.items()))
        raise TrainingDataError(
            f"Too few samples per class (minimum {min_per_class}): {detail}. "
            "Use a larger study area or more points."
        )
    return X, y.astype(str), dict(sorted(counts.items()))


def train_model(X, y, random_state=config.RANDOM_STATE):
    """Fit the model. X: (n_points, 8) features in FEATURE_NAMES order. y: class names."""
    X_clean, y_clean, _counts = validate_training_data(X, y)
    model = build_model(random_state)
    model.fit(X_clean, y_clean)
    return model
