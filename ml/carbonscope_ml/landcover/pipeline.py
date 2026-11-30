"""Reproducible training pipeline for the land-cover model.

Steps:
1. Sample pixels per WorldCover class inside the study area (stratified, fixed seed), so rare
   classes are not missed by chance. Each class gets up to the same number of points.
2. Get monthly NDVI/NDWI for each point and build the 8 features (same code as inference).
3. Check the training data: no empty data, no unknown labels, enough usable points per class.
   Classes with no pixels in the area are reported and left out; classes with too few usable
   points stop training with a table of the actual counts. The minimum is never lowered.
4. Train the Random Forest.
5. If a hand-checked CSV is given, evaluate on those points (accuracy, Macro-F1, per class).
6. Save the model bundle and its metadata to ml/models/ and return a report.

Run from the ml/ folder:

    python -m carbonscope_ml.landcover.pipeline \
        --aoi area.geojson --year 2024 --n-points 500 \
        --checked data/checked_points.csv --report data/last_report.json

The checked CSV has columns: lon,lat,label  (label = a WorldCover class name, e.g. tree_cover).
"""

import argparse
import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn

from .. import config
from ..errors import EarthEngineError, TrainingDataError
from ..geojson import geojson_bbox
from . import sentinel
from .classes import WORLDCOVER_CLASSES
from .diagnostics import class_table, describe_series, format_class_table, format_report
from .evaluate import evaluate
from .features import FEATURE_NAMES, build_feature_matrix
from .predict import DEFAULT_MODEL_PATH, save_bundle
from .train import VALID_LABELS, prior_weights, train_model, validate_training_data

logger = logging.getLogger(__name__)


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


def samples_per_class(n_points):
    """Points requested in each WorldCover class: n_points shared evenly, never below the minimum."""
    return max(config.MIN_POINTS_PER_CLASS, n_points // len(WORLDCOVER_CLASSES))


def _training_sample(aoi_geojson, n_points, seed, exclude=None):
    """Stratified sample plus the exact WorldCover pixel count per class in the area.

    exclude: optional held-out blocks; training points stay clear of them.
    Returns (points per class requested, points, WorldCover class of each point, pixel counts).
    """
    per_class = samples_per_class(n_points)
    available = sentinel.worldcover_pixel_counts(aoi_geojson, exclude=exclude)
    points, labels = sentinel.stratified_sample(aoi_geojson, points_per_class=per_class, seed=seed,
                                                exclude=exclude)
    return per_class, points, labels, available


def collect_training_rows(aoi_geojson, year, n_points, seed, exclude=None):
    """Stratified training sample with satellite features, plus the per-class table.

    Raises TrainingDataError when the area has no pixels or no point has complete features.
    Returns a dict with: per_class, points, labels, X (features), keep (rows with a class),
    available (pixel counts), table (per-class counts), diag (satellite diagnostics).
    """
    per_class, points, labels, available = _training_sample(aoi_geojson, n_points, seed, exclude)
    if not points:
        raise TrainingDataError(
            "No land-cover pixels were found in this study area.\n"
            + format_class_table(class_table(per_class, [], [], available=available))
        )

    series = sentinel.point_index_series(points, year)
    X = build_feature_matrix(series)
    keep, diag = _training_diagnostics(points, series, X, labels)
    complete_labels = [labels[i] for i in keep if np.isfinite(X[i]).all()]
    table = class_table(per_class, labels, complete_labels, available=available)
    logger.info("%s\n%s", format_report(diag), format_class_table(table))

    if diag["points_complete"] == 0:
        try:
            scenes = sentinel.scene_counts(points, year)
        except EarthEngineError as exc:
            scenes = None
            logger.warning("Scene counts could not be read: %s", exc)
        raise TrainingDataError(
            "No training rows have complete satellite features.\n"
            + format_report(diag, scenes) + "\n" + format_class_table(table)
        )
    return {"per_class": per_class, "points": points, "labels": labels, "X": X, "keep": keep,
            "available": available, "table": table, "diag": diag}


def _training_diagnostics(points, series, X, labels):
    """Diagnostics for the points that have a WorldCover class."""
    keep = [i for i, label in enumerate(labels) if label is not None]
    idx = np.array(keep, dtype=int)
    diag = describe_series(
        {"ndvi": series["ndvi"][idx], "ndwi": series["ndwi"][idx]},
        X[idx],
        points_sampled=len(points),
        features_returned=series.get("features_returned", len(points)),
        points_without_label=len(points) - len(keep),
    )
    return keep, diag


def _warnings(table):
    """Plain-language notes about the sample that the report must carry."""
    notes = []
    for row in table:
        if row["status"] == "absent" and row["class"] == "herbaceous_wetland":
            notes.append("herbaceous_wetland is absent from the study area. The model cannot predict it, "
                         "so the wetland screening check can miss wetland in a parcel.")
        elif row["status"] == "absent":
            notes.append(f"{row['class']} is absent from the study area and is left out of training.")
        if row.get("short"):
            notes.append(f"{row['class']}: the sample returned {row['sampled']} points but the area has "
                         f"{row['available_pixels']} pixels of this class. This is a sampling shortfall.")
    return notes


def run_pipeline(aoi_geojson, year=config.DEFAULT_YEAR, n_points=config.DEFAULT_POINTS,
                 model_path=DEFAULT_MODEL_PATH, checked_csv=None, seed=config.RANDOM_STATE):
    """Train on WorldCover classes, evaluate on hand-checked points, save the model bundle."""
    if not config.MIN_YEAR <= year <= config.MAX_YEAR:
        raise ValueError(f"year must be from {config.MIN_YEAR} to {config.MAX_YEAR}")
    aoi_bbox = geojson_bbox(aoi_geojson)

    rows = collect_training_rows(aoi_geojson, year, n_points, seed)
    per_class, points, labels = rows["per_class"], rows["points"], rows["labels"]
    available, table, keep, diag = rows["available"], rows["table"], rows["keep"], rows["diag"]

    try:
        X_train, y_train, class_counts = validate_training_data(
            rows["X"][keep], [labels[i] for i in keep]
        )
    except TrainingDataError as exc:
        raise TrainingDataError(f"{exc}\n{format_class_table(table)}") from exc
    weights = prior_weights(y_train, available)
    model = train_model(X_train, y_train, random_state=seed, sample_weight=weights)
    weight_per_class = {name: round(available[name] / count, 4) for name, count in class_counts.items()}

    evaluation, evaluation_labels, unseen = None, "none (no checked CSV given)", []
    if checked_csv:
        checked_points, checked_labels = load_checked_points(checked_csv)
        X_checked = build_feature_matrix(sentinel.point_index_series(checked_points, year))
        evaluation = evaluate(model, X_checked, np.array(checked_labels))
        evaluation_labels = "hand-checked points"
        unseen = sorted(set(checked_labels) - set(model.classes_))

    absent = [row["class"] for row in table if row["status"] == "absent"]
    warnings = _warnings(table)
    for message in warnings:
        logger.warning("%s", message)
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_area_bbox": list(aoi_bbox),
        "year": year,
        "n_points_requested": n_points,
        "n_points_sampled": len(points),
        "n_training_points": int(len(y_train)),
        "class_counts": class_counts,
        "class_sample_counts": table,
        "classes_absent_from_study_area": absent,
        "warnings": warnings,
        "sampling": {
            "method": "stratified by WorldCover class (Earth Engine stratifiedSample)",
            "points_per_class_requested": per_class,
            "seed": seed,
        },
        "weighting": {
            "method": "area prior: each training row of a class carries weight "
                      "(WorldCover pixels of the class) / (usable rows of the class)",
            "class_weight": "none (sample weights used instead)",
            "weight_per_class": weight_per_class,
        },
        "feature_names": list(FEATURE_NAMES),
        "random_state": seed,
        "data_sources": {
            "satellite": config.S2_COLLECTION,
            "max_cloud_percent": config.MAX_CLOUD_PERCENT,
            "cloud_mask": "SCL classes " + ", ".join(str(c) for c in config.SCL_BAD_CLASSES) + " removed",
            "reflectance_scaling": "band value / 10000; no BOA offset (HARMONIZED is already shifted)",
            "labels": config.WORLDCOVER_COLLECTION,
            "label_year_note": f"WorldCover is a {config.WORLDCOVER_YEAR} map used with {year} features",
        },
        "library_versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "evaluation": evaluation,
        "evaluation_labels": evaluation_labels,
        "classes_unseen_in_training": unseen,
        "satellite_diagnostics": diag,
    }
    model_file = save_bundle(model, metadata, model_path)

    return {**metadata, "model_path": str(model_file)}


def diagnose(aoi_geojson, year=config.DEFAULT_YEAR, n_points=500, seed=config.RANDOM_STATE):
    """Sample the study area and report where satellite data is lost. Trains nothing and saves nothing.

    Returns (text, diagnostics, scene_counts).
    """
    if not config.MIN_YEAR <= year <= config.MAX_YEAR:
        raise ValueError(f"year must be from {config.MIN_YEAR} to {config.MAX_YEAR}")
    per_class, points, labels, available = _training_sample(aoi_geojson, n_points, seed)
    if not points:
        raise TrainingDataError(
            "No land-cover pixels were found in this study area.\n"
            + format_class_table(class_table(per_class, [], [], available=available))
        )
    series = sentinel.point_index_series(points, year)
    X = build_feature_matrix(series)
    keep, diag = _training_diagnostics(points, series, X, labels)
    complete_labels = [labels[i] for i in keep if np.isfinite(X[i]).all()]
    table = class_table(per_class, labels, complete_labels, available=available)
    scenes = sentinel.scene_counts(points, year)
    text = format_report(diag, scenes) + "\n" + format_class_table(table)
    return text, diag, scenes


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the CarbonScope land-cover model.")
    parser.add_argument("--aoi", required=True, help="GeoJSON file with the study area polygon")
    parser.add_argument("--year", type=int, default=config.DEFAULT_YEAR)
    parser.add_argument("--n-points", type=int, default=500,
                        help="approximate total training points, shared evenly across the "
                             "11 WorldCover classes (at least 5 per class)")
    parser.add_argument("--checked", help="CSV of hand-checked points (lon,lat,label)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="where to save the model")
    parser.add_argument("--report", help="optional path to write the JSON report")
    parser.add_argument("--diagnose", action="store_true",
                        help="report where satellite data is lost; train and save nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.checked and not Path(args.checked).is_file():
        parser.error(f"checked CSV not found: {args.checked}")
    aoi = json.loads(Path(args.aoi).read_text(encoding="utf-8"))
    if args.diagnose:
        text, _diag, _scenes = diagnose(aoi, year=args.year, n_points=args.n_points)
        print(text)
        return None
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
