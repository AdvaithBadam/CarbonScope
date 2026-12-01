"""Check parcel GeoJSON before any Earth Engine call.

Rules (kept simple for the mini project):
- A GeoJSON Feature with a Polygon geometry, or a bare Polygon geometry.
- One exterior ring only (no holes), closed (first point == last point), at least 3 corners.
- Coordinates are [longitude, latitude] numbers inside the supported area (Karnataka).
- Area between MIN_AREA_KM2 and MAX_AREA_KM2.

Not checked yet: self-intersecting rings and MultiPolygon parcels (rejected as unsupported).
The limits come from carbonscope_ml.config and are provisional until the team confirms them.
"""

import math
from dataclasses import dataclass

from . import config
from .errors import ParcelValidationError


@dataclass(frozen=True)
class ValidatedParcel:
    feature: dict          # clean GeoJSON Feature with a Polygon geometry
    area_km2: float
    bbox: tuple            # (min_lon, min_lat, max_lon, max_lat)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def polygon_area_km2(coords):
    """Approximate area of a small polygon from [(lon, lat), ...] using a local flat projection."""
    lat0 = sum(lat for _, lat in coords) / len(coords)
    km_per_deg_lon = 111.320 * math.cos(math.radians(lat0))
    km_per_deg_lat = 110.574
    pts = [(lon * km_per_deg_lon, lat * km_per_deg_lat) for lon, lat in coords]
    total = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _outer_ring(geojson):
    """Return the list of raw [lon, lat] positions, after checking the GeoJSON shape."""
    if not isinstance(geojson, dict):
        raise ParcelValidationError(["Parcel must be a GeoJSON object"])

    if geojson.get("type") == "Feature":
        geometry = geojson.get("geometry")
    elif geojson.get("type") == "Polygon":
        geometry = geojson
    else:
        raise ParcelValidationError(['GeoJSON type must be "Feature" or "Polygon"'])

    if not isinstance(geometry, dict) or geometry.get("type") != "Polygon":
        raise ParcelValidationError(["Geometry must be a Polygon (MultiPolygon is not supported yet)"])

    rings = geometry.get("coordinates")
    if not isinstance(rings, list) or not rings:
        raise ParcelValidationError(["Polygon has no coordinates"])
    if len(rings) > 1:
        raise ParcelValidationError(["Polygon holes are not supported; send only the outer ring"])

    ring = rings[0]
    if not isinstance(ring, list) or len(ring) < 4:
        raise ParcelValidationError(["Polygon ring needs at least 3 corners plus a closing point"])
    return ring


def _ring_coords(ring):
    errors, coords = [], []
    for i, pos in enumerate(ring):
        if not (isinstance(pos, list) and len(pos) >= 2 and _is_number(pos[0]) and _is_number(pos[1])):
            errors.append(f"Position {i} must be [longitude, latitude] with numbers")
            continue
        coords.append((float(pos[0]), float(pos[1])))
    if errors:
        raise ParcelValidationError(errors)
    return coords


def geojson_bbox(geojson):
    """Bounding box (min_lon, min_lat, max_lon, max_lat) of a Feature or Polygon. No area limits.

    Used for study areas that may be larger than a single parcel (training data).
    """
    ring = _ring_coords(_outer_ring(geojson))
    lons = [lon for lon, _ in ring]
    lats = [lat for _, lat in ring]
    return (min(lons), min(lats), max(lons), max(lats))


def validate_parcel(geojson, bounds=None, min_area=None, max_area=None):
    """Return a ValidatedParcel, or raise ParcelValidationError listing all problems."""
    bounds = bounds or config.KARNATAKA_BOUNDS
    min_area = config.MIN_AREA_KM2 if min_area is None else min_area
    max_area = config.MAX_AREA_KM2 if max_area is None else max_area

    coords = _ring_coords(_outer_ring(geojson))

    errors = []
    if coords[0] != coords[-1]:
        errors.append("Polygon ring must be closed (first and last position must be equal)")

    if any(not (-180 <= lon <= 180 and -90 <= lat <= 90) for lon, lat in coords):
        errors.append("Coordinates are out of range (longitude -180..180, latitude -90..90)")
    elif any(
        not (bounds["min_lon"] <= lon <= bounds["max_lon"] and bounds["min_lat"] <= lat <= bounds["max_lat"])
        for lon, lat in coords
    ):
        errors.append(
            "Parcel is outside the supported area (Karnataka). "
            "Check that positions are [longitude, latitude], not [latitude, longitude]"
        )

    if not errors:
        area = polygon_area_km2(coords)
        if area < min_area:
            errors.append(f"Parcel is too small ({area:.4f} km2; minimum {min_area} km2)")
        elif area > max_area:
            errors.append(f"Parcel is too large ({area:.2f} km2; maximum {max_area} km2)")

    if errors:
        raise ParcelValidationError(errors)

    lons = [lon for lon, _ in coords]
    lats = [lat for _, lat in coords]
    feature = {
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[lon, lat] for lon, lat in coords]],
        },
    }
    return ValidatedParcel(
        feature=feature,
        area_km2=polygon_area_km2(coords),
        bbox=(min(lons), min(lats), max(lons), max(lats)),
    )
