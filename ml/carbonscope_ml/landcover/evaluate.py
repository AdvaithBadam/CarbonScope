"""Check the model on points that were labelled by hand.

Reports:
- accuracy : share of points predicted correctly
- macro_f1 : average F1 over classes (treats rare classes fairly)
"""

from sklearn.metrics import accuracy_score, f1_score

from .train import clean_rows


def evaluate(model, X, y):
    X_clean, y_clean = clean_rows(X, y)
    if len(X_clean) == 0:
        raise ValueError("No evaluation rows left after removing missing values.")
    y_pred = model.predict(X_clean)
    return {
        "accuracy": float(accuracy_score(y_clean, y_pred)),
        "macro_f1": float(f1_score(y_clean, y_pred, average="macro", zero_division=0)),
        "n_points": int(len(y_clean)),
    }
