"""Spatial holdout evaluation of the land-cover model, scored against ESA WorldCover.

What it does
1. Cuts the study area into HOLDOUT_GRID x HOLDOUT_GRID blocks and holds out a seeded random
   share of them (split.py). Training never sees points inside the held-out blocks, and keeps
   HOLDOUT_BUFFER_M metres away from them.
2. Trains a model on the rest of the area with the same code as the production pipeline.
3. Scores that model on points inside the held-out blocks:
   - stratified: up to a fixed number of WorldCover pixels per class. Rare classes are visible,
     but this set is balanced, so its overall accuracy does not describe the area.
   - natural: uniform random points. Its class shares match the area, so it is the area-weighted view.
4. Writes a JSON report and a readable Markdown summary.

What it measures
Agreement with ESA WorldCover 2021 labels. WorldCover is a weak label, not field-verified
ground truth, so these numbers are not real-world land-cover accuracy. The satellite features
come from the year given with --year, so the labels and features come from different years.

Run from ml/:

    python -m carbonscope_ml.landcover.holdout --aoi karnataka-study-area.geojson \
        --year 2024 --n-points 500 --report data/holdout_evaluation.json
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .. import config
from ..errors import TrainingDataError
from ..geojson import geojson_bbox
from . import sentinel
from .classes import WORLDCOVER_CLASSES
from .features import build_feature_matrix
from .metrics import classification_metrics, majority_baseline, share_comparison
from .pipeline import collect_training_rows, samples_per_class
from .split import spatial_split
from .train import prior_weights, train_model, validate_training_data

logger = logging.getLogger(__name__)

REPORT_VERSION = 1


def _score(model, year, points, labels):
    """Score points against their WorldCover labels. Returns (metrics, reference labels, predictions)."""
    total = len(points)
    kept = [(p, l) for p, l in zip(points, labels) if l is not None]
    if not kept:
        raise TrainingDataError("No holdout points have a WorldCover class, so the holdout cannot be scored.")
    kept_points = [p for p, _ in kept]
    reference = [l for _, l in kept]

    X = build_feature_matrix(sentinel.point_index_series(kept_points, year))
    complete = np.isfinite(X).all(axis=1)
    if not complete.any():
        raise TrainingDataError(
            "No holdout points have complete satellite features, so the holdout cannot be scored."
        )
    y_true = [label for label, ok in zip(reference, complete) if ok]
    y_pred = [str(v) for v in model.predict(X[complete])]
    metrics = classification_metrics(y_true, y_pred)
    metrics.update({
        "points_requested": total,
        "dropped_no_worldcover_class": total - len(kept),
        "dropped_incomplete_satellite_features": int((~complete).sum()),
    })
    return metrics, y_true, y_pred


def _holdout_warnings(available_aoi, available_train, available_holdout, natural, min_support):
    """Plain-language notes about what the holdout can and cannot tell you."""
    notes = []
    for name in WORLDCOVER_CLASSES.values():
        if available_aoi.get(name, 0) == 0:
            continue
        if available_train.get(name, 0) == 0:
            notes.append(f"{name} is absent from the training area, so the model cannot predict it. "
                         "Its held-out points are scored as misses.")
        if available_holdout.get(name, 0) == 0:
            notes.append(f"{name} has no pixels in the held-out blocks, so it is not evaluated.")
        elif natural["per_class"].get(name, {}).get("support", 0) < min_support:
            notes.append(f"{name} has fewer than {min_support} reference points in the natural holdout, "
                         "so its scores are unreliable.")
    if natural["dropped_incomplete_satellite_features"] > 0.2 * natural["points_requested"]:
        notes.append("More than 20% of natural holdout points lacked complete satellite features. "
                     "Check the satellite diagnostics before trusting these numbers.")
    return notes


def run_holdout_evaluation(aoi_geojson, year=config.DEFAULT_YEAR, n_points=config.DEFAULT_POINTS,
                           seed=config.RANDOM_STATE, grid=config.HOLDOUT_GRID,
                           holdout_fraction=config.HOLDOUT_FRACTION):
    """Train on the training blocks, score on the held-out blocks. Returns the report dict."""
    if not config.MIN_YEAR <= year <= config.MAX_YEAR:
        raise ValueError(f"year must be from {config.MIN_YEAR} to {config.MAX_YEAR}")

    split = spatial_split(geojson_bbox(aoi_geojson), grid=grid, holdout_fraction=holdout_fraction, seed=seed)
    holdout_polygons = split.holdout_polygons()

    rows = collect_training_rows(aoi_geojson, year, n_points, seed, exclude=holdout_polygons)
    keep, labels = rows["keep"], rows["labels"]
    X_train, y_train, class_counts = validate_training_data(
        rows["X"][keep], [labels[i] for i in keep]
    )
    available_train = rows["available"]
    weights = prior_weights(y_train, available_train)
    model = train_model(X_train, y_train, random_state=seed, sample_weight=weights)

    available_holdout = sentinel.worldcover_pixel_counts(aoi_geojson, cells=holdout_polygons)
    available_aoi = sentinel.worldcover_pixel_counts(aoi_geojson)

    eval_per_class = max(config.MIN_POINTS_PER_CLASS, samples_per_class(n_points) // 2)
    strat_points, strat_labels = sentinel.stratified_sample(
        aoi_geojson, points_per_class=eval_per_class, seed=seed, cells=holdout_polygons
    )
    stratified, _, _ = _score(model, year, strat_points, strat_labels)

    natural_points = sentinel.sample_points(aoi_geojson, n_points=n_points, seed=seed, cells=holdout_polygons)
    natural_labels = sentinel.worldcover_labels(natural_points)
    natural, natural_reference, natural_predicted = _score(model, year, natural_points, natural_labels)
    natural["land_cover_shares"] = share_comparison(natural_reference, natural_predicted)

    majority_class = max(available_train, key=available_train.get)
    baseline = majority_baseline(natural_reference, majority_class)

    warnings = _holdout_warnings(available_aoi, available_train, available_holdout, natural,
                                 config.EVAL_MIN_SUPPORT)
    return {
        "report": "holdout_evaluation",
        "report_version": REPORT_VERSION,
        "reference": {
            "name": "ESA WorldCover land-cover map",
            "collection": config.WORLDCOVER_COLLECTION,
            "map_year": config.WORLDCOVER_YEAR,
            "field_verified": False,
            "what_is_measured": "agreement with WorldCover labels on held-out blocks, not accuracy "
                                "against real-world land cover",
        },
        "features": {
            "satellite": config.S2_COLLECTION,
            "year": year,
            "temporal_note": (f"Labels are the {config.WORLDCOVER_YEAR} WorldCover map and features are "
                              f"{year} satellite data. Land cover can change between the two years, so some "
                              "disagreement comes from time alone."),
        },
        "design": {
            "type": "spatial holdout",
            "grid": grid,
            "blocks_total": grid * grid,
            "holdout_block_ids": list(split.holdout_ids),
            "holdout_fraction_requested": holdout_fraction,
            "training_buffer_m": config.HOLDOUT_BUFFER_M,
            "seed": seed,
            "n_points_requested": n_points,
        },
        "training": {
            "rows_used": int(len(y_train)),
            "class_counts": class_counts,
            "available_pixels_training_area": {k: int(v) for k, v in available_train.items()},
            "weighting": "area prior (class sample weights from WorldCover pixel shares)",
        },
        "holdout_stratified": {
            "description": f"up to {eval_per_class} WorldCover pixels per class inside the held-out blocks "
                           "(balanced; shows rare classes)",
            "points_per_class_requested": eval_per_class,
            **stratified,
        },
        "holdout_natural": {
            "description": "uniform random points inside the held-out blocks (matches area shares)",
            **natural,
            "baseline_always_majority": baseline,
        },
        "classes": {
            "absent_from_study_area": sorted(k for k, v in available_aoi.items() if v == 0),
            "absent_from_training_area": sorted(k for k, v in available_train.items() if v == 0),
            "absent_from_holdout_area": sorted(k for k, v in available_holdout.items() if v == 0),
            "available_pixels_holdout_area": {k: int(v) for k, v in available_holdout.items()},
        },
        "warnings": warnings,
        "limitations": [
            "Accuracy here is agreement with WorldCover, a weak label, not field-verified accuracy.",
            "The land-cover share comparison is the number that matters for a parcel result. Under overlapping "
            "classes the predicted shares can be biased toward the most common class, so read the total "
            "variation distance alongside the per-class differences.",
            f"Labels are from {config.WORLDCOVER_YEAR} and features from {year}; part of the disagreement is "
            "land-cover change between the years.",
            f"Training points stay at least {config.HOLDOUT_BUFFER_M} m from the held-out blocks. Points "
            "near a block edge can still resemble points on the other side.",
            "One seeded split gives one estimate. Repeat with other --seed values to see how much it moves.",
            "The saved production model is trained on the whole study area. These numbers describe the "
            "holdout model, not the saved one.",
        ],
    }


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _section(title, block):
    lines = [f"## {title}", "", block["description"], ""]
    lines += [f"- Points scored: {block['n_points']} (requested {block['points_requested']}; "
              f"dropped without WorldCover class {block['dropped_no_worldcover_class']}, "
              f"dropped with incomplete satellite features {block['dropped_incomplete_satellite_features']})",
              f"- Overall accuracy: {block['overall_accuracy']:.3f}",
              f"- Balanced accuracy: {block['balanced_accuracy']:.3f}",
              f"- Macro F1: {block['macro_f1']:.3f}", ""]
    per_class = block["per_class"]
    lines += _table(["Class", "Precision", "Recall", "F1", "Reference points"],
                    [[name, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", v["support"]]
                     for name, v in per_class.items()])
    lines.append("")
    cm = block["confusion_matrix"]
    lines += ["Confusion matrix (rows: WorldCover reference; columns: model prediction):", ""]
    lines += _table(["reference \\ predicted"] + cm["labels"],
                    [[label] + row for label, row in zip(cm["labels"], cm["counts"])])
    lines.append("")
    if block["predicted_but_absent_from_reference"]:
        lines.append("Predicted but absent from the reference: "
                     + ", ".join(block["predicted_but_absent_from_reference"]) + ".")
        lines.append("")
    return lines


def format_summary(report):
    """A readable Markdown summary of the holdout report."""
    ref = report["reference"]
    feat = report["features"]
    design = report["design"]
    lines = [
        "# Holdout evaluation: agreement with ESA WorldCover",
        "",
        f"**What this measures:** {ref['what_is_measured']}. WorldCover is a weak label and is "
        "**not field-verified**.",
        "",
        f"**Reference labels:** {ref['name']}, {ref['map_year']} map. "
        f"**Satellite features:** {feat['year']}.",
        "",
        f"**Temporal mismatch:** {feat['temporal_note']}",
        "",
        "## Design",
        "",
        f"- Spatial holdout: {design['grid']} x {design['grid']} blocks; "
        f"{len(design['holdout_block_ids'])} held out (ids {design['holdout_block_ids']}), seed {design['seed']}.",
        f"- Training keeps at least {design['training_buffer_m']} m from held-out blocks.",
        f"- Training rows: {report['training']['rows_used']}; weighting: {report['training']['weighting']}.",
        "",
    ]
    lines += _section("Natural holdout (matches the area's class shares)", report["holdout_natural"])
    base = report["holdout_natural"]["baseline_always_majority"]
    lines += [f"Baseline (always predict {base['predicted_class']}): overall accuracy "
              f"{base['overall_accuracy']:.3f}, balanced accuracy {base['balanced_accuracy']:.3f}.", ""]
    shares = report["holdout_natural"]["land_cover_shares"]
    lines += ["### Land-cover shares on the natural holdout", "",
              "These are the shares a parcel result would report, compared with WorldCover on the same points.", ""]
    lines += _table(["Class", "WorldCover share", "Predicted share", "Difference"],
                    [[name, f"{v['reference_share']:.3f}", f"{v['predicted_share']:.3f}", f"{v['difference']:+.3f}"]
                     for name, v in shares["per_class"].items()])
    lines += ["", f"Total variation distance: {shares['total_variation_distance']:.3f} "
                  "(0 = shares match exactly; 1 = completely different).", ""]
    lines += _section("Stratified holdout (balanced; shows rare classes)", report["holdout_stratified"])
    lines += ["## Classes", ""]
    for key, label in (("absent_from_study_area", "Absent from the study area"),
                       ("absent_from_training_area", "Absent from the training area"),
                       ("absent_from_holdout_area", "Absent from the held-out blocks")):
        values = report["classes"][key]
        lines.append(f"- {label}: {', '.join(values) if values else 'none'}")
    lines.append("")
    lines += ["## Warnings", ""]
    lines += [f"- {w}" for w in report["warnings"]] or ["- none"]
    lines += ["", "## Limitations", ""]
    lines += [f"- {l}" for l in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the land-cover model on held-out blocks.")
    parser.add_argument("--aoi", required=True, help="GeoJSON file with the study area polygon")
    parser.add_argument("--year", type=int, default=config.DEFAULT_YEAR)
    parser.add_argument("--n-points", type=int, default=500)
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    parser.add_argument("--report", default="data/holdout_evaluation.json", help="JSON report path")
    parser.add_argument("--summary", help="Markdown summary path (default: the report path with .md)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    aoi = json.loads(Path(args.aoi).read_text(encoding="utf-8"))
    report = run_holdout_evaluation(aoi, year=args.year, n_points=args.n_points, seed=args.seed)

    report_path = Path(args.report)
    summary_path = Path(args.summary) if args.summary else report_path.with_suffix(".md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = format_summary(report)
    summary_path.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"JSON report: {report_path}\nSummary: {summary_path}")
    return report


if __name__ == "__main__":
    main()
