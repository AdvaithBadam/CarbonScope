"""Check the model on points that were labelled by hand.

Reports:
- accuracy : share of points predicted correctly
- macro_f1 : average F1 over the classes present (treats rare classes fairly)
- per_class: precision, recall and F1 for each class, so weak classes are visible
"""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from ..errors import TrainingDataError
from .features import FEATURE_NAMES


def evaluate(model_or_bundle, X, y):
    """Score a trained model (or a loaded bundle) on hand-labelled points.

    Rows with missing features are dropped. Raises TrainingDataError if nothing is left.
    """
    model = model_or_bundle["model"] if isinstance(model_or_bundle, dict) else model_or_bundle
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=object)
    if X.size == 0 or X.shape[1] != len(FEATURE_NAMES) or X.shape[0] != y.shape[0]:
        raise TrainingDataError("Evaluation features and labels do not match the model's features.")

    complete = ~np.isnan(X).any(axis=1)
    X, y = X[complete], y[complete].astype(str)
    if y.size == 0:
        raise TrainingDataError("No evaluation points have complete satellite features.")

    y_pred = model.predict(X)
    labels = sorted(set(y) | set(y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "n_points": int(len(y)),
        "per_class": {
            label: {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f), 4),
                "support": int(s),
            }
            for label, p, r, f, s in zip(labels, precision, recall, f1, support)
        },
    }
