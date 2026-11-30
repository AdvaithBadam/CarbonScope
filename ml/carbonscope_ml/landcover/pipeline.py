"""Reproducible training pipeline for the land-cover model.

Steps:
1. Sample random points inside the study area (Earth Engine, fixed seed).
2. Get monthly NDVI/NDWI for each point and build the 8 features (same code as inference).
3. Get ESA WorldCover labels for the same points (weak labels).
4. Check the training data (no empty data, no unknown labels, enough points per class).
5. Train the Random Forest.
6. If a hand-checked CSV is given, evaluate on those points (accuracy, Macro-F1, per class).
7. Save the model bundle and its metadata to ml/models/ and return a report.

Run from the ml/ folder:

    python -m carbonscope_ml.landcover.pipeline \
        --aoi area.geojson --year 2024 --n-points 500 \
        --checked data/checked_points.csv --report data/last_report.json

The checked CSV has columns: lon,lat,label  (label = a WorldCover class name, e.g. tree_cover).
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn

from .. import config
from ..errors import TrainingDataError
from ..geojson import geojson_bbox
from . import sentinel
from .evaluate import evaluate
from .features import FEATURE_NAMES, build_feature_matrix
from .predict import DEFAULT_MODEL_PATH, save_bundle
from .train import VALID_LABELS, train_model, validate_training_data


def load_checked_points(csv_path):
    """Read hand-checked points. Returns (points, labels). Raises ValueError on unknown labels."""
    points, labels, bad = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"lon", "lat", "label"} <= set(reader.fieldnames or []):
            raise TrainingDataError("The checked CSV must have the columns lon, lat, label.")
        for line_no, row in enumerate(reader, start=2):
            label = (row["label"] or "").strip()
            if label not in VALID_LABELS:
                bad.append(f"line {line_no}: '{label}'")
                continue
            try:
                points.append((float(row["lon"]), float(row["lat"])))
            except (TypeError, ValueError):
                bad.append(f"line {line_no}: coordinates are not numbers")
                continue
            labels.append(label)
    if bad:
        raise TrainingDataError("Invalid rows in checked CSV: " + "; ".join(bad))
    if not points:
        raise TrainingDataError(f"No rows found in {csv_path}")
    return points, labels


def run_pipeline(aoi_geojson, year=config.DEFAULT_YEAR, n_points=config.DEFAULT_POINTS,
                 model_path=DEFAULT_MODEL_PATH, checked_csv=None, seed=config.RANDOM_STATE):
    """Train on WorldCover weak labels, evaluate on hand-checked points, save the model bundle."""
    if not config.MIN_YEAR <= year <= config.MAX_YEAR:
        raise ValueError(f"year must be from {config.MIN_YEAR} to {config.MAX_YEAR}")
    aoi_bbox = geojson_bbox(aoi_geojson)

    points = sentinel.sample_points(aoi_geojson, n_points=n_points, seed=seed)
    if not points:
        raise TrainingDataError("No sample points were returned for this study area.")

    series = sentinel.point_index_series(points, year)
    X = build_feature_matrix(series)
    weak_labels = sentinel.worldcover_labels(points)

    keep = [i for i, label in enumerate(weak_labels) if label is not None]
    if not keep:
        raise TrainingDataError("No points had a WorldCover label. Try a different area or year.")
    X_train, y_train, class_counts = validate_training_data(
        X[keep], [weak_labels[i] for i in keep]
    )
    model = train_model(X_train, y_train, random_state=seed)

    evaluation, evaluation_labels, unseen = None, "none (no checked CSV given)", []
    if checked_csv:
        checked_points, checked_labels = load_checked_points(checked_csv)
        X_checked = build_feature_matrix(sentinel.point_index_series(checked_points, year))
        evaluation = evaluate(model, X_checked, np.array(checked_labels))
        evaluation_labels = "hand-checked points"
        unseen = sorted(set(checked_labels) - set(model.classes_))

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_area_bbox": list(aoi_bbox),
        "year": year,
        "n_points_requested": n_points,
        "n_points_sampled": len(points),
        "n_training_points": int(len(y_train)),
        "class_counts": class_counts,
        "feature_names": list(FEATURE_NAMES),
        "random_state": seed,
        "data_sources": {
            "satellite": config.S2_COLLECTION,
            "max_cloud_percent": config.MAX_CLOUD_PERCENT,
            "cloud_mask": "SCL classes " + ", ".join(str(c) for c in config.SCL_BAD_CLASSES) + " removed",
            "reflectance_offset": "BOA_ADD_OFFSET applied",
            "labels": config.WORLDCOVER_COLLECTION,
            "label_year_note": f"WorldCover is a {config.WORLDCOVER_YEAR} map used with {year} features",
        },
        "library_versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "evaluation": evaluation,
        "evaluation_labels": evaluation_labels,
        "classes_unseen_in_training": unseen,
    }
    model_file = save_bundle(model, metadata, model_path)

    return {**metadata, "model_path": str(model_file)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the CarbonScope land-cover model.")
    parser.add_argument("--aoi", required=True, help="GeoJSON file with the study area polygon")
    parser.add_argument("--year", type=int, default=config.DEFAULT_YEAR)
    parser.add_argument("--n-points", type=int, default=500)
    parser.add_argument("--checked", help="CSV of hand-checked points (lon,lat,label)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="where to save the model")
    parser.add_argument("--report", help="optional path to write the JSON report")
    args = parser.parse_args(argv)

    if args.checked and not Path(args.checked).is_file():
        parser.error(f"checked CSV not found: {args.checked}")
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
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
