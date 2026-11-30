"""Land-cover classification and trends for one parcel.

Flow of screen_land():
1. Load the trained Random Forest model from ml/models/.
2. Pick random points inside the parcel (Earth Engine).
3. Get monthly NDVI and NDWI for each point (Earth Engine).
4. Build the 8 features per point and predict a land-cover class.
5. Return class shares for the parcel and the NDVI/NDWI trend words.
"""

import numpy as np

from .features import point_feature_vector, trend_label
from .predict import DEFAULT_MODEL_PATH, class_fractions, load_model, predict_points

NDVI_SLOPE_COL = 3   # index of ndvi_slope in FEATURE_NAMES
NDWI_SLOPE_COL = 7   # index of ndwi_slope in FEATURE_NAMES


def screen_land(geojson, year=2024, n_points=200, model_path=DEFAULT_MODEL_PATH):
    """Return land-cover shares and trends for a parcel.

    Result shape:
        {
          "landcover": {"fractions": {"tree_cover": 0.4, ...}, "points_used": 180},
          "trends": {"ndvi": "increasing", "ndwi": "stable"},
        }
    """
    # Load the model first: fails fast with a clear message if it is missing.
    model = load_model(model_path)

    from . import sentinel

    points = sentinel.sample_points(geojson, n_points=n_points)
    series = sentinel.point_index_series(points, year)

    X = np.array([
        point_feature_vector(series["ndvi"][i], series["ndwi"][i])
        for i in range(len(points))
    ])
    labels = predict_points(model, X)
    points_used = sum(label is not None for label in labels)

    def median_slope(col):
        values = X[:, col]
        values = values[~np.isnan(values)]
        return float(np.median(values)) if values.size else float("nan")

    return {
        "landcover": {
            "fractions": class_fractions(labels),
            "points_used": points_used,
        },
        "trends": {
            "ndvi": trend_label(median_slope(NDVI_SLOPE_COL)),
            "ndwi": trend_label(median_slope(NDWI_SLOPE_COL)),
        },
    }
