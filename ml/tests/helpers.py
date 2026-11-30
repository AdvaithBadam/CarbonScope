"""Shared test data: a small square parcel in Karnataka and synthetic land-type features."""

import numpy as np

from carbonscope_ml.landcover.features import FEATURE_NAMES, build_feature_matrix

# A 0.01 x 0.01 degree square (about 1.2 km2) inside Karnataka
PARCEL = {
    "type": "Feature",
    "properties": {},
    "geometry": {"type": "Polygon", "coordinates": [[
        [75.60, 13.30], [75.61, 13.30], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30],
    ]]},
}

# Larger study area for training tests (not validated against the parcel limits)
STUDY_AREA = {
    "type": "Feature",
    "properties": {},
    "geometry": {"type": "Polygon", "coordinates": [[
        [75.50, 13.20], [75.70, 13.20], [75.70, 13.40], [75.50, 13.40], [75.50, 13.20],
    ]]},
}

# Typical per-class index profiles (monthly NDVI and NDWI around these values)
LAND_TYPES = {
    "tree_cover": {"ndvi": 0.70, "ndwi": -0.40},
    "cropland": {"ndvi": 0.40, "ndwi": -0.20},
    "permanent_water": {"ndvi": 0.05, "ndwi": 0.50},
}


def monthly_series(class_names, rng, noise=0.02, nan_rows=()):
    """Monthly NDVI/NDWI arrays for a list of class names, one row per point."""
    n = len(class_names)
    ndvi = np.zeros((n, 12))
    ndwi = np.zeros((n, 12))
    for i, name in enumerate(class_names):
        profile = LAND_TYPES[name]
        ndvi[i] = profile["ndvi"] + rng.normal(0, noise, 12)
        ndwi[i] = profile["ndwi"] + rng.normal(0, noise, 12)
        if i in nan_rows:
            ndvi[i] = np.nan
            ndwi[i] = np.nan
    return {"ndvi": ndvi, "ndwi": ndwi}


def synthetic_training(per_class=40, seed=0, classes=("tree_cover", "cropland", "permanent_water")):
    """Features and labels for clearly separable land types."""
    rng = np.random.default_rng(seed)
    names = []
    for name in classes:
        names += [name] * per_class
    X = build_feature_matrix(monthly_series(names, rng))
    y = np.array(names)
    assert X.shape[1] == len(FEATURE_NAMES)
    return X, y
