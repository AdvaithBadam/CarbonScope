"""Land-cover classification and vegetation/water trends for one parcel.

classify_parcel() is the land-cover step only. The full screening result comes from
carbonscope_ml.screen_land(), which calls this function.

Flow of classify_parcel():
1. Load the trained model bundle from ml/models/ (checks the feature order).
2. Pick random points inside the parcel (Earth Engine).
3. Get monthly NDVI and NDWI for each point (Earth Engine).
4. Build the 8 features per point (same function as training) and predict a land-cover class.
5. Return class shares for the parcel and the NDVI/NDWI trends.
"""

import numpy as np

from .. import config
from .features import FEATURE_NAMES, build_feature_matrix, trend_label
from .predict import DEFAULT_MODEL_PATH, class_fractions, describe_model, load_bundle, predict_points

NDVI_SLOPE_COL = FEATURE_NAMES.index("ndvi_slope")
NDWI_SLOPE_COL = FEATURE_NAMES.index("ndwi_slope")
NDVI_MEAN_COL = FEATURE_NAMES.index("ndvi_mean")
NDWI_MEAN_COL = FEATURE_NAMES.index("ndwi_mean")


def _median_of(X, col):
    values = X[:, col]
    values = values[~np.isnan(values)]
    return float(np.median(values)) if values.size else None


def classify_parcel(geojson, year=config.DEFAULT_YEAR, n_points=config.DEFAULT_POINTS,
                    model_path=DEFAULT_MODEL_PATH):
    """Land-cover shares and trends for a parcel.

    Result shape:
        {
          "landcover": {"fractions": {...}, "points_used": int, "points_sampled": int},
          "trends": {"ndvi": "increasing", "ndwi": "stable",
                     "ndvi_slope_per_year": float|None, "ndwi_slope_per_year": float|None,
                     "ndvi_mean": float|None, "ndwi_mean": float|None},
          "model": {"trained_at": ..., "classes": [...]},
        }
    """
    bundle = load_bundle(model_path)

    from . import sentinel

    points = sentinel.sample_points(geojson, n_points=n_points)
    series = sentinel.point_index_series(points, year)
    X = build_feature_matrix(series)
    labels = predict_points(bundle, X)
    points_used = sum(label is not None for label in labels)

    ndvi_slope = _median_of(X, NDVI_SLOPE_COL)
    ndwi_slope = _median_of(X, NDWI_SLOPE_COL)
    metadata = bundle.get("metadata", {})

    return {
        "landcover": {
            "fractions": class_fractions(labels),
            "points_used": points_used,
            "points_sampled": len(points),
        },
        "trends": {
            "ndvi": trend_label(ndvi_slope if ndvi_slope is not None else float("nan")),
            "ndwi": trend_label(ndwi_slope if ndwi_slope is not None else float("nan")),
            "ndvi_slope_per_year": ndvi_slope,
            "ndwi_slope_per_year": ndwi_slope,
            "ndvi_mean": _median_of(X, NDVI_MEAN_COL),
            "ndwi_mean": _median_of(X, NDWI_MEAN_COL),
        },
        "model": {
            "trained_at": metadata.get("trained_at"),
            "classes": bundle.get("classes", []),
            **describe_model(bundle),
        },
    }


__all__ = ["classify_parcel", "DEFAULT_MODEL_PATH"]
