"""Earth Engine access: random points, Sentinel-2 monthly NDVI/NDWI, WorldCover labels.

This is the only file that talks to Earth Engine. `ee` is imported inside get_ee(),
so the rest of the module (and the offline tests) work without it.

How the satellite data is prepared:
1. Sentinel-2 surface reflectance (COPERNICUS/S2_SR_HARMONIZED), calendar year, scenes with
   less than MAX_CLOUD_PERCENT cloud.
2. Cloud, cloud-shadow, cirrus, no-data and saturated pixels are removed using the SCL band.
3. Reflectance is recalculated with the BOA_ADD_OFFSET property (Sentinel-2 processing
   baseline 04.00 and later), then divided by 10000.
4. One median composite per calendar month. A month with no usable scene stays fully masked,
   so its values come back as missing (NaN), not as an error.
5. NDVI = (B8 - B4) / (B8 + B4) and NDWI = (B3 - B8) / (B3 + B8) for each month.
6. Values are sampled at each point (10 m scale), and missing values stay NaN.

Setup on the machine that runs this (one time): `earthengine authenticate`, then either
`earthengine set_project <project-id>` or set the environment variable EE_PROJECT.
"""

import os

from .. import config
from ..errors import EarthEngineError
from .classes import WORLDCOVER_CLASSES

_initialised = False


def get_ee():
    """Import Earth Engine and initialise it once. Raises EarthEngineError with a clear message."""
    global _initialised
    try:
        import ee
    except ImportError as exc:
        raise EarthEngineError(
            "The earthengine-api package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    if not _initialised:
        project = os.environ.get("EE_PROJECT") or None
        try:
            ee.Initialize(project=project)
        except Exception as exc:
            raise EarthEngineError(
                "Earth Engine is not initialised. Run `earthengine authenticate`, then set the "
                "project with `earthengine set_project <project-id>` or the EE_PROJECT variable."
            ) from exc
        _initialised = True
    return ee


def _feature_collection(ee, points):
    """points: list of (lon, lat). Each feature keeps its index in property 'idx'."""
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"idx": i})
        for i, (lon, lat) in enumerate(points)
    ])


def _cloud_free_reflectance(ee, image):
    """Mask unusable pixels with SCL, then apply the BOA offset and scale to 0..1 reflectance."""
    scl = image.select(config.SCL_BAND)
    bad = None
    for code in config.SCL_BAD_CLASSES:
        test = scl.eq(code)
        bad = test if bad is None else bad.Or(test)

    offset = ee.Number(ee.Algorithms.If(
        image.propertyNames().contains("BOA_ADD_OFFSET"),
        image.get("BOA_ADD_OFFSET"),
        0,
    ))
    reflectance = image.select(list(config.S2_BANDS)).add(offset).divide(10000)
    return reflectance.updateMask(bad.Not())


def _empty_composite(ee):
    """A fully masked image with the same bands, used for months with no usable scene."""
    return (
        ee.Image.constant([0, 0, 0])
        .rename(list(config.S2_BANDS))
        .updateMask(ee.Image.constant(0))
    )


def _monthly_composite(ee, collection, year, month):
    start = ee.Date.fromYMD(year, month, 1)
    month_scenes = (
        collection
        .filterDate(start, start.advance(1, "month"))
        .map(lambda image: _cloud_free_reflectance(ee, image))
    )
    return ee.Image(ee.Algorithms.If(
        month_scenes.size().gt(0),
        month_scenes.median(),
        _empty_composite(ee),
    ))


def build_index_stack(ee, year):
    """One image with 24 bands: ndvi_01..ndvi_12 and ndwi_01..ndwi_12 for the given year.

    Takes the ee module as an argument so tests can pass a mock.
    """
    collection = (
        ee.ImageCollection(config.S2_COLLECTION)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", config.MAX_CLOUD_PERCENT))
    )
    bands = []
    for month in range(1, 13):
        composite = _monthly_composite(ee, collection, year, month)
        bands.append(composite.normalizedDifference(["B8", "B4"]).rename(f"ndvi_{month:02d}"))
        bands.append(composite.normalizedDifference(["B3", "B8"]).rename(f"ndwi_{month:02d}"))
    return ee.Image.cat(bands)


def sample_points(geojson, n_points=config.DEFAULT_POINTS, seed=config.RANDOM_STATE):
    """Random (lon, lat) points inside the study area.

    geojson: a GeoJSON Feature or Polygon geometry dict. May return fewer points than requested
    for very small areas; callers should use len(result).
    """
    ee = get_ee()
    geometry = geojson["geometry"] if geojson.get("type") == "Feature" else geojson
    try:
        region = ee.Geometry(geometry)
        collection = ee.FeatureCollection.randomPoints(region=region, points=n_points, seed=seed)
        features = collection.getInfo()["features"]
    except Exception as exc:
        raise EarthEngineError(f"Random point sampling failed: {exc}") from exc
    return [tuple(f["geometry"]["coordinates"]) for f in features]


def point_index_series(points, year):
    """Monthly NDVI and NDWI for each point over one calendar year.

    Returns {"ndvi": array (n_points, 12), "ndwi": array (n_points, 12)}.
    NaN marks a month with no usable satellite data at that point.
    """
    import numpy as np

    n = len(points)
    ndvi = np.full((n, 12), np.nan)
    ndwi = np.full((n, 12), np.nan)
    if n == 0:
        return {"ndvi": ndvi, "ndwi": ndwi}

    ee = get_ee()
    try:
        stack = build_index_stack(ee, year)
        sampled = stack.sampleRegions(
            collection=_feature_collection(ee, points),
            scale=config.SCALE_METERS,
            geometries=False,
        )
        features = sampled.getInfo()["features"]
    except Exception as exc:
        raise EarthEngineError(f"Sentinel-2 sampling failed for {year}: {exc}") from exc

    for feature in features:
        props = feature["properties"]
        i = props["idx"]
        for month in range(12):
            value = props.get(f"ndvi_{month + 1:02d}")
            if value is not None:
                ndvi[i, month] = value
            value = props.get(f"ndwi_{month + 1:02d}")
            if value is not None:
                ndwi[i, month] = value
    return {"ndvi": ndvi, "ndwi": ndwi}


def worldcover_labels(points):
    """Class name for each point from ESA WorldCover (weak labels). None where unknown."""
    labels = [None] * len(points)
    if not points:
        return labels

    ee = get_ee()
    try:
        # WorldCover is an ImageCollection of tiles, so it cannot be loaded with ee.Image().
        # Keep the tiles that touch a sample point, join them into one image, and read "Map".
        lon_lat = [[lon, lat] for lon, lat in points]
        tiles = ee.ImageCollection(config.WORLDCOVER_COLLECTION).filterBounds(
            ee.Geometry.MultiPoint(lon_lat)
        )
        wc = tiles.mosaic().select("Map")
        sampled = wc.sampleRegions(
            collection=_feature_collection(ee, points),
            scale=config.SCALE_METERS,
            geometries=False,
        )
        features = sampled.getInfo()["features"]
    except Exception as exc:
        raise EarthEngineError(f"WorldCover label lookup failed: {exc}") from exc

    for feature in features:
        props = feature["properties"]
        code = props.get("Map")
        if code in WORLDCOVER_CLASSES:
            labels[props["idx"]] = WORLDCOVER_CLASSES[code]
    return labels
