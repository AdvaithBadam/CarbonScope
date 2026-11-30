"""Earth Engine access: stratified WorldCover samples, random points, Sentinel-2 monthly NDVI/NDWI.

Training points come from stratified_sample (up to the same number of pixels per WorldCover
class). The parcel check uses uniform random points from sample_points.

This is the only file that talks to Earth Engine. `ee` is imported inside get_ee(),
so the rest of the module (and the offline tests) work without it.

How the satellite data is prepared:
1. Sentinel-2 surface reflectance (COPERNICUS/S2_SR_HARMONIZED), calendar year, scenes with
   less than MAX_CLOUD_PERCENT cloud.
2. Cloud, cloud-shadow, cirrus, no-data and saturated pixels are removed using the SCL band.
3. Reflectance is the band value divided by 10000. The HARMONIZED collection already shifts
   newer scenes into the same range as older ones, so no further offset is added.
4. One median composite per calendar month. A month with no usable scene stays fully masked.
5. NDVI = (B8 - B4) / (B8 + B4) and NDWI = (B3 - B8) / (B3 + B8) for each month.
6. Masked months are filled with MISSING_INDEX_VALUE before sampling, because Earth Engine
   drops a whole sample point when any of its bands is masked. The value is turned back into
   NaN after sampling. Missing months stay NaN; no value is invented.

Setup on the machine that runs this (one time): `earthengine authenticate`, then either
`earthengine set_project <project-id>` or set the environment variable EE_PROJECT.
"""

import os

from .. import config
from ..errors import EarthEngineError
from .classes import WORLDCOVER_CLASSES

_initialised = False

# NDVI and NDWI always lie in [-1, 1]. Masked months are filled with this value before
# sampling and are read back as NaN. Any value outside [-1, 1] is treated as missing too.
MISSING_INDEX_VALUE = -2.0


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
    """Mask unusable pixels with SCL, then scale to 0..1 reflectance.

    No BOA_ADD_OFFSET is applied here. The HARMONIZED collection already shifts newer scenes
    into the same value range as older ones, so adding the offset again would bias the result.
    """
    scl = image.select(config.SCL_BAND)
    bad = None
    for code in config.SCL_BAD_CLASSES:
        test = scl.eq(code)
        bad = test if bad is None else bad.Or(test)

    reflectance = image.select(list(config.S2_BANDS)).divide(10000)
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


REGION_PADDING_DEGREES = 0.01


def _points_region(ee, points):
    """A rectangle around the sample points. Used to keep only the scenes that cover them."""
    lons = [lon for lon, _ in points]
    lats = [lat for _, lat in points]
    pad = REGION_PADDING_DEGREES
    return ee.Geometry.Rectangle([min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad])


def _scene_collection(ee, year, region=None):
    """Sentinel-2 scenes for the calendar year with cloud below the limit.

    With a region, only scenes that overlap it are kept. Without this, every monthly median
    would be computed over all scenes in the world for that month.
    """
    collection = (
        ee.ImageCollection(config.S2_COLLECTION)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", config.MAX_CLOUD_PERCENT))
    )
    if region is not None:
        collection = collection.filterBounds(region)
    return collection


def build_index_stack(ee, year, region=None):
    """One image with 24 bands: ndvi_01..ndvi_12 and ndwi_01..ndwi_12 for the given year.

    Takes the ee module as an argument so tests can pass a mock.
    """
    collection = _scene_collection(ee, year, region)
    bands = []
    for month in range(1, 13):
        composite = _monthly_composite(ee, collection, year, month)
        bands.append(composite.normalizedDifference(["B8", "B4"]).rename(f"ndvi_{month:02d}"))
        bands.append(composite.normalizedDifference(["B3", "B8"]).rename(f"ndwi_{month:02d}"))
    # Earth Engine's sampleRegions drops the whole point if any band is masked there. Filling
    # the masked months with a marker keeps every point; the marker is read back as NaN.
    return ee.Image.cat(bands).unmask(MISSING_INDEX_VALUE)


def _region(ee, geojson, cells=None, exclude=None):
    """The area to sample from, as an Earth Engine geometry.

    cells: optional list of polygon coordinate lists; the area is limited to them (held-out blocks).
    exclude: optional list of polygon coordinate lists; the area keeps HOLDOUT_BUFFER_M metres
    away from them (training points stay clear of the held-out blocks).
    """
    geometry = geojson["geometry"] if geojson.get("type") == "Feature" else geojson
    region = ee.Geometry(geometry)
    if cells is not None:
        if not cells:
            raise ValueError("cells must not be empty")
        region = region.intersection(ee.Geometry.MultiPolygon(cells), 1)
    if exclude:
        region = region.difference(
            ee.Geometry.MultiPolygon(exclude).buffer(config.HOLDOUT_BUFFER_M), 1
        )
    return region


def sample_points(geojson, n_points=config.DEFAULT_POINTS, seed=config.RANDOM_STATE, cells=None):
    """Random (lon, lat) points inside the study area.

    geojson: a GeoJSON Feature or Polygon geometry dict. May return fewer points than requested
    for very small areas; callers should use len(result).
    """
    ee = get_ee()
    try:
        region = _region(ee, geojson, cells)
        collection = ee.FeatureCollection.randomPoints(region=region, points=n_points, seed=seed)
        features = collection.getInfo()["features"]
    except Exception as exc:
        raise EarthEngineError(f"Random point sampling failed: {exc}") from exc
    return [tuple(f["geometry"]["coordinates"]) for f in features]


def stratified_sample(geojson, points_per_class=config.MIN_POINTS_PER_CLASS, seed=config.RANDOM_STATE,
                      cells=None, exclude=None):
    """Pixel centres for each WorldCover class in the study area, up to points_per_class each.

    Earth Engine draws the pixels per class from the WorldCover map, so rare classes are not
    left out by chance. A class with fewer pixels than requested gives all of its pixels, and
    no pixel is repeated. A class with no pixels in the area gives none.

    Returns (points, labels): points are (lon, lat) tuples, labels are WorldCover class names.
    """
    ee = get_ee()
    codes = list(WORLDCOVER_CLASSES.keys())
    try:
        region = _region(ee, geojson, cells, exclude)
        land_cover = (
            ee.ImageCollection(config.WORLDCOVER_COLLECTION)
            .filterBounds(region)
            .mosaic()
            .select("Map")
        )
        sample = land_cover.stratifiedSample(
            numPoints=points_per_class,
            classBand="Map",
            region=region,
            scale=config.SCALE_METERS,
            seed=seed,
            classValues=codes,
            classPoints=[points_per_class] * len(codes),
            dropNulls=True,
            geometries=True,
        )
        features = sample.getInfo()["features"]
    except Exception as exc:
        raise EarthEngineError(f"Stratified sampling of land-cover classes failed: {exc}") from exc

    points, labels, seen = [], [], set()
    for feature in features:
        lon, lat = feature["geometry"]["coordinates"]
        code = feature["properties"].get("Map")
        point = (float(lon), float(lat))
        if code not in WORLDCOVER_CLASSES or point in seen:
            continue   # unknown class, or a pixel already taken: never keep a duplicate
        seen.add(point)
        points.append(point)
        labels.append(WORLDCOVER_CLASSES[code])
    return points, labels


def worldcover_pixel_counts(geojson, cells=None, exclude=None):
    """Exact number of WorldCover pixels of each class in the study area (2021 map).

    A count of 0 means the class is absent from the area. This is a full count of the pixels,
    not a sample, so it shows whether the stratified sample could have found enough points.
    Returns {class name: pixel count} for every WorldCover class.
    """
    ee = get_ee()
    try:
        region = _region(ee, geojson, cells, exclude)
        land_cover = (
            ee.ImageCollection(config.WORLDCOVER_COLLECTION)
            .filterBounds(region)
            .mosaic()
            .select("Map")
        )
        histogram = land_cover.reduceRegion(
            reducer=ee.Reducer.frequencyHistogram(),
            geometry=region,
            scale=config.SCALE_METERS,
            maxPixels=10 ** 10,
            tileScale=4,
        ).getInfo()
    except Exception as exc:
        raise EarthEngineError(f"WorldCover pixel count failed: {exc}") from exc

    raw = (histogram or {}).get("Map") or {}
    by_code = {}
    for key, value in raw.items():
        try:
            by_code[int(float(key))] = int(value)
        except (TypeError, ValueError):
            continue   # not a class value; ignore rather than guess
    return {name: by_code.get(code, 0) for code, name in WORLDCOVER_CLASSES.items()}


def point_index_series(points, year):
    """Monthly NDVI and NDWI for each point over one calendar year.

    Returns {"ndvi": array (n_points, 12), "ndwi": array (n_points, 12), "features_returned": int}.
    NaN marks a month with no usable satellite data at that point.
    features_returned is how many sample features Earth Engine sent back. If it is less than
    len(points), some points were dropped by Earth Engine.
    """
    import numpy as np

    n = len(points)
    ndvi = np.full((n, 12), np.nan)
    ndwi = np.full((n, 12), np.nan)
    if n == 0:
        return {"ndvi": ndvi, "ndwi": ndwi, "features_returned": 0}

    ee = get_ee()
    try:
        stack = build_index_stack(ee, year, region=_points_region(ee, points))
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
            ndvi[i, month] = _index_value(props.get(f"ndvi_{month + 1:02d}"))
            ndwi[i, month] = _index_value(props.get(f"ndwi_{month + 1:02d}"))
    return {"ndvi": ndvi, "ndwi": ndwi, "features_returned": len(features)}


def _index_value(value):
    """A sampled NDVI or NDWI value, or NaN if the month had no usable data."""
    if value is None:
        return float("nan")
    value = float(value)
    if not -1.0 <= value <= 1.0:   # includes MISSING_INDEX_VALUE
        return float("nan")
    return value


def scene_counts(points, year):
    """Number of Sentinel-2 scenes per month that pass the date, cloud and location filters.

    A diagnostic only: it is used to explain why training data is empty.
    Returns a list of 12 integers, January first.
    """
    if not points:
        return [0] * 12

    ee = get_ee()
    try:
        region = _points_region(ee, points)
        collection = _scene_collection(ee, year, region)
        counts = []
        for month in range(1, 13):
            start = ee.Date.fromYMD(year, month, 1)
            scenes = collection.filterDate(start, start.advance(1, "month"))
            counts.append(int(scenes.size().getInfo()))
    except Exception as exc:
        raise EarthEngineError(f"Sentinel-2 scene count failed for {year}: {exc}") from exc
    return counts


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
