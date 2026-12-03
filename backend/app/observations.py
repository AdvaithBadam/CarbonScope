"""Sample public Sentinel-2 surface-reflectance imagery inside a validated parcel."""
import json
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.features import geometry_mask, geometry_window
from rasterio.warp import transform_geom
from rasterio.windows import bounds, from_bounds
from fastapi import HTTPException

CATALOG = "https://earth-search.aws.element84.com/v1/search"
BANDS = ("green", "red", "nir", "scl")


def measure(item, geometry):
    assets = item["assets"]
    for name in BANDS:
        if not assets.get(name, {}).get("href", "").startswith("https://sentinel-cogs.s3.us-west-2.amazonaws.com/"):
            return None
    with rasterio.open(assets["scl"]["href"]) as src:
        # The supported Karnataka parcels are in northern WGS84 UTM tiles.
        # Explicit definitions avoid depending on a system-wide EPSG database.
        zone = item["properties"]["mgrs:utm_zone"]
        polygon = transform_geom("+proj=longlat +ellps=WGS84 +type=crs",
                                 f"+proj=utm +zone={int(zone)} +ellps=WGS84 +units=m +type=crs", geometry)
        window = geometry_window(src, [polygon], boundless=True)
        if (window.col_off < 0 or window.row_off < 0 or window.col_off + window.width > src.width
                or window.row_off + window.height > src.height or window.width*window.height > 500_000):
            return None
        mask = src.read(1, window=window)
        extent = bounds(window, src.transform)
        inside = geometry_mask([polygon], mask.shape, src.window_transform(window), invert=True)
    valid = inside & np.isin(mask, [4, 5, 6])
    if not valid.any():
        return None
    values = {}
    for name in BANDS[:3]:
        asset = assets[name]
        with rasterio.open(asset["href"]) as src:
            band = src.read(1, window=from_bounds(*extent, src.transform), out_shape=mask.shape, masked=True)
        meta = asset["raster:bands"][0]
        value = band.astype(float).filled(np.nan)*meta["scale"] + meta.get("offset", 0)
        valid &= np.isfinite(value) & (value >= 0)
        values[name] = value
    red, nir, green = (values[name] for name in ("red", "nir", "green"))
    valid &= (nir+red > 0) & (green+nir > 0)
    if not valid.any():
        return None
    def median_index(a, b):
        return round(float(np.median((a[valid]-b[valid])/(a[valid]+b[valid]))), 3)
    return {"date": item["properties"]["datetime"][:10], "scene": item["id"],
            "ndvi": median_index(nir, red), "ndwi": median_index(green, nir),
            "usable": int(valid.sum()), "inside": int(inside.sum())}


def observe(geojson):
    from ml.carbonscope_ml import validate_parcel, ParcelValidationError
    try:
        parcel = validate_parcel(geojson)
    except ParcelValidationError as exc:
        raise HTTPException(400, exc.errors) from None
    query = urlencode({"collections": "sentinel-2-l2a", "bbox": ",".join(map(str, parcel.bbox)),
                       "query": json.dumps({"eo:cloud_cover": {"lt": 20}}),
                       "limit": 30, "sortby": "-properties.datetime"})
    try:
        with urlopen(CATALOG+"?"+query, timeout=12) as response:
            scenes = json.load(response)["features"]
        best = None
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="12"):
            for scene in scenes[:4]:
                sample = measure(scene, parcel.feature["geometry"])
                if sample and (not best or sample["usable"]/sample["inside"] > best["usable"]/best["inside"]):
                    best = sample
                if best and best["usable"] >= 0.9*best["inside"]:
                    break
        if best:
            return best
    except (OSError, ValueError, KeyError, rasterio.errors.RasterioError):
        raise HTTPException(502, "The public Sentinel-2 imagery could not be read. Retry the observation later.") from None
    raise HTTPException(422, "No usable parcel observation in the candidate scenes. Verify current cover on site.")
