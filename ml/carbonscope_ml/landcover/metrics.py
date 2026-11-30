"""Agreement between predicted labels and reference labels (ESA WorldCover).

The reference is a weak label: a land-cover map, not field-verified ground truth. Every
number here measures agreement with that map, so the report must say so.

- overall accuracy: share of points where prediction equals reference.
- balanced accuracy: average recall over the reference classes, so a common class cannot
  hide poor results for rare classes.
- macro F1: average F1 over every class that appears in the reference or the predictions.
  A class that is predicted but absent from the reference gets F1 = 0 and is listed.
"""

from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


def classification_metrics(y_true, y_pred):
    y_true = [str(v) for v in y_true]
    y_pred = [str(v) for v in y_pred]
    if not y_true:
        raise ValueError("No reference labels to score.")
    if len(y_true) != len(y_pred):
        raise ValueError("Reference and predicted labels must have the same length.")

    labels = sorted(set(y_true) | set(y_pred))
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    counts = confusion_matrix(y_true, y_pred, labels=labels).astype(int).tolist()
    reference_counts = Counter(y_true)
    return {
        "n_points": len(y_true),
        "overall_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "rows": "reference label (WorldCover)",
            "columns": "predicted label",
            "counts": counts,
        },
        "predicted_but_absent_from_reference": sorted(l for l in labels if reference_counts[l] == 0),
    }


def share_comparison(y_true, y_pred):
    """How close the predicted class shares are to the reference shares.

    A parcel result reports the predicted shares of its random points, so this is the number
    that matters for the product. total_variation_distance is half the sum of the absolute
    differences: 0 means the shares match exactly, 1 means they are completely different.
    """
    y_true = [str(v) for v in y_true]
    y_pred = [str(v) for v in y_pred]
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Reference and predicted labels must be non-empty and the same length.")
    n = len(y_true)
    reference = Counter(y_true)
    predicted = Counter(y_pred)
    per_class = {}
    for name in sorted(set(reference) | set(predicted)):
        per_class[name] = {
            "reference_share": round(reference[name] / n, 4),
            "predicted_share": round(predicted[name] / n, 4),
            "difference": round((predicted[name] - reference[name]) / n, 4),
        }
    distance = 0.5 * sum(abs(row["difference"]) for row in per_class.values())
    return {
        "per_class": per_class,
        "total_variation_distance": round(distance, 4),
        "note": "Predicted shares are counts of hard predictions on random points, compared with the "
                "WorldCover shares of the same points.",
    }


def majority_baseline(y_true, majority_label):
    """Score a model that always predicts one class. A useful floor for the metrics above."""
    y_true = [str(v) for v in y_true]
    always = [str(majority_label)] * len(y_true)
    return {
        "predicted_class": str(majority_label),
        "overall_accuracy": round(float(accuracy_score(y_true, always)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, always)), 4),
    }
