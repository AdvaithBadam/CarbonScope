"""Plain-language diagnostics: where satellite data was lost before training.

Every sample point is either used for training or discarded. This module counts both, and
for each discarded point it records the first reason that applies. It never fills in or
invents values.
"""

from collections import Counter

import numpy as np

from .. import config
from .classes import WORLDCOVER_CLASSES
from .features import MONTHS

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

REASONS = {
    "no_ndvi_values": "no NDVI value in any month",
    "no_ndwi_values": "no NDWI value in any month",
    "one_ndvi_month": "only one month with NDVI, so the NDVI trend cannot be calculated",
    "one_ndwi_month": "only one month with NDWI, so the NDWI trend cannot be calculated",
    "other": "other incomplete features",
}


def describe_series(series, X, points_sampled, features_returned, points_without_label=0):
    """Count usable and discarded points for one training run.

    series: {"ndvi": (n, 12), "ndwi": (n, 12)} as returned by sentinel.point_index_series.
    X: (n, 8) feature matrix built from the same series.
    points_sampled: how many random points were requested from Earth Engine.
    features_returned: how many sample features Earth Engine sent back.
    points_without_label: points dropped because WorldCover gave no label.
    """
    ndvi = np.asarray(series["ndvi"], dtype=float)
    ndwi = np.asarray(series["ndwi"], dtype=float)
    X = np.asarray(X, dtype=float)
    n = ndvi.shape[0]

    valid_ndvi = ~np.isnan(ndvi)
    valid_ndwi = ~np.isnan(ndwi)
    complete = np.isfinite(X).all(axis=1) if n else np.zeros(0, dtype=bool)

    reasons = {key: 0 for key in REASONS}
    for i in np.flatnonzero(~complete):
        ndvi_months = int(valid_ndvi[i].sum())
        ndwi_months = int(valid_ndwi[i].sum())
        if ndvi_months == 0:
            reasons["no_ndvi_values"] += 1
        elif ndwi_months == 0:
            reasons["no_ndwi_values"] += 1
        elif ndvi_months == 1:
            reasons["one_ndvi_month"] += 1
        elif ndwi_months == 1:
            reasons["one_ndwi_month"] += 1
        else:
            reasons["other"] += 1

    return {
        "points_sampled": int(points_sampled),
        "features_returned": int(features_returned),
        "points_without_label": int(points_without_label),
        "points_with_features": int(n),
        "points_complete": int(complete.sum()),
        "points_discarded": int((~complete).sum()),
        "discard_reasons": reasons,
        "valid_ndvi_per_month": [int(v) for v in valid_ndvi.sum(axis=0)] if n else [0] * MONTHS,
        "valid_ndwi_per_month": [int(v) for v in valid_ndwi.sum(axis=0)] if n else [0] * MONTHS,
    }


def likely_cause(diag, scene_counts=None):
    """One sentence that points at the stage where the data was lost."""
    if scene_counts is not None:
        empty = [MONTH_NAMES[i] for i, count in enumerate(scene_counts) if count == 0]
        if len(empty) == MONTHS:
            return ("No Sentinel-2 scenes passed the year, cloud and location filters in any month. "
                    "Check the year, MAX_CLOUD_PERCENT in config.py, and the study area.")
        if empty:
            return ("No Sentinel-2 scenes passed the filters in " + ", ".join(empty) + ". "
                    "Those months have no satellite data for this area.")
    if diag["features_returned"] < diag["points_sampled"]:
        return (f"Earth Engine returned values for only {diag['features_returned']} of "
                f"{diag['points_sampled']} sample points.")
    if diag["points_complete"] == 0 and sum(diag["valid_ndvi_per_month"]) == 0:
        return ("Scenes exist but no pixel at any sample point has a valid NDVI value. "
                "Every pixel is masked. Check the cloud mask (SCL) settings in config.py.")
    if diag["points_complete"] == 0:
        return ("Some values exist, but no point has enough months for a trend. "
                "See the discard reasons below.")
    return "Some points were discarded. See the discard reasons below."


def format_report(diag, scene_counts=None):
    """Readable text for logs, the CLI and error messages. Contains no invented numbers."""
    lines = [
        "Satellite diagnostics",
        f"- Points sampled: {diag['points_sampled']}",
        f"- Sample values returned by Earth Engine: {diag['features_returned']}",
    ]
    if diag["points_without_label"]:
        lines.append(f"- Points without a WorldCover label (dropped): {diag['points_without_label']}")
    lines.append(f"- Points with complete features: {diag['points_complete']}")
    lines.append(f"- Points discarded: {diag['points_discarded']}")
    if diag["points_discarded"]:
        lines.append("- Discard reasons:")
        for key, count in diag["discard_reasons"].items():
            if count:
                lines.append(f"    {count} point(s): {REASONS[key]}")
    lines.append("- Points with valid NDVI per month: " + " ".join(
        f"{MONTH_NAMES[i]}={v}" for i, v in enumerate(diag["valid_ndvi_per_month"])))
    lines.append("- Points with valid NDWI per month: " + " ".join(
        f"{MONTH_NAMES[i]}={v}" for i, v in enumerate(diag["valid_ndwi_per_month"])))
    if scene_counts is not None:
        lines.append("- Sentinel-2 scenes per month after filters: " + " ".join(
            f"{MONTH_NAMES[i]}={v}" for i, v in enumerate(scene_counts)))
    lines.append("Likely cause: " + likely_cause(diag, scene_counts))
    return "\n".join(lines)


def class_table(requested_per_class, sampled_labels, complete_labels, available=None):
    """One row per WorldCover class with the actual counts.

    requested_per_class: how many points were asked for in each class.
    sampled_labels: the class of every point Earth Engine returned.
    complete_labels: the class of every point that also has complete satellite features.
    available: optional {class name: WorldCover pixels in the area}, from worldcover_pixel_counts.

    Status: "absent" (no pixel of this class in the area), "too_few" (fewer than
    MIN_POINTS_PER_CLASS usable points), or "ok". With `available`, absence is decided by the
    full pixel count, and "short" is True when the sample returned fewer pixels than both the
    request and the available count allow (a sampling problem, not a study-area problem).
    """
    sampled = Counter(sampled_labels)
    complete = Counter(complete_labels)
    requested = int(requested_per_class)
    rows = []
    for name in WORLDCOVER_CLASSES.values():
        s, c = sampled.get(name, 0), complete.get(name, 0)
        row = {"class": name, "requested": requested, "sampled": int(s),
               "complete_features": int(c)}
        if available is not None:
            pixels = int(available.get(name, 0))
            row["available_pixels"] = pixels
            absent = pixels == 0
            row["short"] = bool(not absent and s < min(requested, pixels))
        else:
            absent = s == 0
            row["short"] = False
        if absent:
            status = "absent"
        elif c < config.MIN_POINTS_PER_CLASS:
            status = "too_few"
        else:
            status = "ok"
        row["status"] = status
        rows.append(row)
    return rows


def format_class_table(rows):
    """Readable per-class counts. Explains absent, too-few and short classes."""
    lines = [f"Land-cover sample counts (requested per class: {rows[0]['requested'] if rows else 0}, "
             f"minimum usable per class: {config.MIN_POINTS_PER_CLASS}):"]
    for row in rows:
        available = (f"available {row['available_pixels']} pixels, "
                     if "available_pixels" in row else "")
        detail = ""
        if row["status"] == "absent":
            detail = "  no pixels of this class in the study area (WorldCover 2021)"
        elif row["status"] == "too_few":
            detail = "  too few usable points: use a larger study area or more points"
        if row.get("short"):
            detail += "  sample returned fewer pixels than the area has"
        lines.append(f"  {row['class']}: {available}sampled {row['sampled']}, complete features "
                     f"{row['complete_features']}, {row['status']}{detail}")
    return "\n".join(lines)
