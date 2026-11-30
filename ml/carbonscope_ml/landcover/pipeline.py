"""End-to-end training pipeline for the land-cover model.

Steps:
1. Sample random points inside the study area (Earth Engine).
2. Get monthly NDVI/NDWI for each point and build the 8 features.
3. Get ESA WorldCover labels for the same points (weak labels) and train the Random Forest.
4. If a hand-checked CSV is given, evaluate the model on those points (accuracy, Macro-F1).
5. Save the model to ml/models/ and return a short report.

Run from the ml/ folder:

    python -m carbonscope_ml.landcover.pipeline \
        --aoi area.geojson --year 2024 --n-points 500 \
        --checked ../ml/data/checked_points.csv

The checked CSV has columns: lon,lat,label  (label = a WorldCover class name, e.g. tree_cover).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import sentinel
from .classes import WORLDCOVER_CLASSES
from .evaluate import evaluate
from .features import FEATURE_NAMES, point_feature_vector
from .predict import DEFAULT_MODEL_PATH
from .train import save_model, train_model

VALID_LABELS = set(WORLDCOVER_CLASSES.values())


def build_feature_matrix(series):
    """Turn {"ndvi": (n,12), "ndwi": (n,12)} into an (n, 8) feature matrix."""
    n_points = series["ndvi"].shape[0]
    return np.array([
        point_feature_vector(series["ndvi"][i], series["ndwi"][i])
        for i in range(n_points)
    ]).reshape(n_points, len(FEATURE_NAMES))


def load_checked_points(csv_path):
    """Read hand-checked points. Returns (points, labels). Raises on unknown labels."""
    points, labels, bad = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            label = row["label"].strip()
            if label not in VALID_LABELS:
                bad.append(f"line {line_no}: '{label}'")
                continue
            points.append((float(row["lon"]), float(row["lat"])))
            labels.append(label)
    if bad:
        raise ValueError("Unknown labels in checked CSV: " + "; ".join(bad))
    if not points:
        raise ValueError(f"No rows found in {csv_path}")
    return points, labels


def run_pipeline(aoi_geojson, year, n_points, model_path=DEFAULT_MODEL_PATH,
                 checked_csv=None, seed=42):
    """Train on WorldCover weak labels, evaluate on hand-checked points, save the model."""
    points = sentinel.sample_points(aoi_geojson, n_points=n_points, seed=seed)
    if not points:
        raise ValueError("No sample points were returned for this area.")

    series = sentinel.point_index_series(points, year)
    X = build_feature_matrix(series)
    weak_labels = sentinel.worldcover_labels(points)

    # Keep only points that have a WorldCover label and usable features.
    keep = [i for i, label in enumerate(weak_labels) if label is not None]
    X_train = X[keep]
    y_train = np.array([weak_labels[i] for i in keep])
    if len(y_train) == 0:
        raise ValueError("No points had a WorldCover label. Try a different area or year.")

    model = train_model(X_train, y_train, random_state=seed)

    report = {
        "year": year,
        "points_sampled": len(points),
        "points_used_for_training": int(len(y_train)),
        "training_labels": "ESA WorldCover v200 (weak labels)",
        "class_counts": {k: int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "feature_names": FEATURE_NAMES,
    }

    if checked_csv:
        checked_points, checked_labels = load_checked_points(checked_csv)
        X_checked = build_feature_matrix(sentinel.point_index_series(checked_points, year))
        report["evaluation"] = evaluate(model, X_checked, np.array(checked_labels))
        report["evaluation_labels"] = "hand-checked points"
    else:
        report["evaluation"] = None
        report["evaluation_labels"] = "none (no checked CSV given)"

    report["model_path"] = str(save_model(model, model_path))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the CarbonScope land-cover model.")
    parser.add_argument("--aoi", required=True, help="GeoJSON file with the study area polygon")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--n-points", type=int, default=500)
    parser.add_argument("--checked", help="CSV of hand-checked points (lon,lat,label)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="where to save the model")
    parser.add_argument("--report", help="optional path to write the JSON report")
    args = parser.parse_args(argv)

    aoi = json.loads(Path(args.aoi).read_text(encoding="utf-8"))
    report = run_pipeline(
        aoi_geojson=aoi,
        year=args.year,
        n_points=args.n_points,
        model_path=Path(args.model),
        checked_csv=args.checked,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
