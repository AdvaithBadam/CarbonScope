"""Earth Engine access: random points in a parcel, Sentinel-2 monthly values, WorldCover labels.

This is the only file that needs Earth Engine. `ee` is imported inside the
functions, so the rest of the module (and the tests) work without it.

Setup (already done on the dev machine):
    earthengine authenticate
    earthengine set_project <your-project>
Optionally set the environment variable EE_PROJECT to the same project id.
"""

import os

from .classes import WORLDCOVER_CLASSES

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
WORLDCOVER_IMAGE = "ESA/WorldCover/v200"
SCALE_METERS = 10          # Sentinel-2 and WorldCover are both 10 m
MAX_CLOUD_PERCENT = 20     # skip scenes with more cloud than this


def get_ee():
    """Import Earth Engine and make sure it is initialised."""
    import ee

    try:
        ee.Initialize(project=os.environ.get("EE_PROJECT"))
    except Exception:
        # Already initialised, or needs project: ee raises in both cases.
        pass
    return ee


def _feature_collection(ee, points):
    """points: list of (lon, lat). Each feature keeps its index in property 'idx'."""
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"idx": i})
        for i, (lon, lat) in enumerate(points)
    ])


def sample_points(geojson, n_points=200, seed=42):
    """Random (lon, lat) points inside the parcel.

    geojson: a GeoJSON Feature or Polygon/MultiPolygon geometry dict.
    """
    ee = get_ee()
    geometry = geojson["geometry"] if geojson.get("type") == "Feature" else geojson
    region = ee.Geometry(geometry)
    fc = ee.FeatureCollection.randomPoints(region=region, points=n_points, seed=seed)
    features = fc.getInfo()["features"]
    return [tuple(f["geometry"]["coordinates"]) for f in features]


def point_index_series(points, year):
    """Monthly NDVI and NDWI for each point over one year.

    Returns {"ndvi": array (n_points, 12), "ndwi": array (n_points, 12)}.
    NaN where a month has no usable satellite image.
    """
    import numpy as np

    ee = get_ee()
    s2 = (
        ee.ImageCollection(S2_COLLECTION)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PERCENT))
    )

    bands = []
    for month in range(1, 13):
        start = ee.Date.fromYMD(year, month, 1)
        monthly = s2.filterDate(start, start.advance(1, "month")).median()
        bands.append(monthly.normalizedDifference(["B8", "B4"]).rename(f"ndvi_{month:02d}"))
        bands.append(monthly.normalizedDifference(["B3", "B8"]).rename(f"ndwi_{month:02d}"))
    stack = ee.Image.cat(bands)

    fc = _feature_collection(ee, points)
    sampled = stack.sampleRegions(collection=fc, scale=SCALE_METERS, geometries=False)

    ndvi = np.full((len(points), 12), np.nan)
    ndwi = np.full((len(points), 12), np.nan)
    for feature in sampled.getInfo()["features"]:
        props = feature["properties"]
        i = props["idx"]
        for month in range(12):
            value_ndvi = props.get(f"ndvi_{month + 1:02d}")
            value_ndwi = props.get(f"ndwi_{month + 1:02d}")
            if value_ndvi is not None:
                ndvi[i, month] = value_ndvi
            if value_ndwi is not None:
                ndwi[i, month] = value_ndwi
    return {"ndvi": ndvi, "ndwi": ndwi}


def worldcover_labels(points):
    """Class name for each point from ESA WorldCover (weak labels). None if unknown."""
    ee = get_ee()
    wc = ee.Image(WORLDCOVER_IMAGE).select("Map")
    fc = _feature_collection(ee, points)
    sampled = wc.sampleRegions(collection=fc, scale=SCALE_METERS, geometries=False)

    labels = [None] * len(points)
    for feature in sampled.getInfo()["features"]:
        props = feature["properties"]
        code = props.get("Map")
        if code in WORLDCOVER_CLASSES:
            labels[props["idx"]] = WORLDCOVER_CLASSES[code]
    return labels
