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


def build_model(random_state=config.RANDOM_STATE, class_weight="balanced"):
    """A small, beginner-friendly Random Forest.

    class_weight="balanced" is the default for direct calls without sample weights. The
    pipeline passes sample weights that follow the study area's class shares instead, so it
    uses class_weight=None (see prior_weights).
    """
    return RandomForestClassifier(
        n_estimators=200,
        class_weight=class_weight,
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


def prior_weights(y, available):
    """Sample weights that make the training classes follow the study area's pixel shares.

    A training row of class c gets weight available[c] / rows[c], so the rows of each class add
    up to that class's share of the area. Without this, a sample balanced by design would make
    the model treat rare classes as common, and the parcel shares it reports would be inflated
    for them. available: {class name: WorldCover pixels in the training region}.
    """
    y = [str(label) for label in y]
    counts = Counter(y)
    weights = []
    for label in y:
        pixels = int(available.get(label, 0))
        if pixels <= 0:
            raise TrainingDataError(
                f"{label} has no pixels in the training area, so its training rows cannot be weighted."
            )
        weights.append(pixels / counts[label])
    return np.asarray(weights, dtype=float)


def train_model(X, y, random_state=config.RANDOM_STATE, sample_weight=None):
    """Fit the model. X: (n_points, 8) features in FEATURE_NAMES order. y: class names.

    sample_weight: optional, one weight per row (see prior_weights). With weights the forest is
    not class-balanced; the weights carry the class shares instead.
    """
    X_array = np.asarray(X, dtype=float)
    if sample_weight is not None and len(sample_weight) != X_array.shape[0]:
        raise TrainingDataError("There must be one sample weight per training row.")
    X_clean, y_clean, _counts = validate_training_data(X_array, y)
    if sample_weight is None:
        model = build_model(random_state)
        model.fit(X_clean, y_clean)
        return model
    weights = np.asarray(sample_weight, dtype=float)
    complete = ~np.isnan(X_array).any(axis=1)
    model = build_model(random_state, class_weight=None)
    model.fit(X_clean, y_clean, sample_weight=weights[complete])
    return model
