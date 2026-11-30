"""Parcel screening service: the one call the backend makes.

    from carbonscope_ml import screen_parcel
    result = screen_parcel(geojson, year=2024, n_points=200)

Steps: validate the parcel -> check inputs -> run the existing land-cover code
(landcover.screen_land) -> add flags, notes and limitations -> return a plain dict.

The backend maps the exceptions to HTTP status codes (see ml/README.md).
"""

import logging
from pathlib import Path

from . import landcover
from .geojson import ParcelValidationError, validate_parcel
from .landcover.predict import DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)

SERVICE_VERSION = "0.1.0"
MIN_YEAR = 2017        # first full year of Sentinel-2 surface reflectance
MAX_YEAR = 2025
MIN_POINTS = 20
MAX_POINTS = 1000
DEFAULT_POINTS = 200

WATER_CLASSES = ("permanent_water", "herbaceous_wetland", "mangroves")
TREE_CLASS = "tree_cover"
# Provisional thresholds for flags. The CCTS rules module owns the real decisions.
WATER_FLAG_SHARE = 0.05
TREE_FLAG_SHARE = 0.30

LIMITATIONS = [
    "Satellite observations cannot establish complete historical eligibility of the parcel.",
    "Historical land-use evidence may be required before the project can proceed.",
    "This is a pre-eligibility screening, not a validation, verification or certification.",
]


class ModelNotAvailableError(RuntimeError):
    """The trained land-cover model file is missing on the server."""


class MLServiceError(RuntimeError):
    """Satellite data or model inference failed. The message is safe to show to users."""


def _check_inputs(year, n_points):
    errors = []
    if not isinstance(year, int) or isinstance(year, bool) or not MIN_YEAR <= year <= MAX_YEAR:
        errors.append(f"year must be an integer from {MIN_YEAR} to {MAX_YEAR}")
    if not isinstance(n_points, int) or isinstance(n_points, bool) or not MIN_POINTS <= n_points <= MAX_POINTS:
        errors.append(f"n_points must be an integer from {MIN_POINTS} to {MAX_POINTS}")
    if errors:
        raise ParcelValidationError(errors)


def _build_response(parcel, raw, year, n_points):
    fractions = raw["landcover"]["fractions"]
    points_used = raw["landcover"]["points_used"]

    if points_used == 0:
        return {
            "status": "no_satellite_data",
            "service_version": SERVICE_VERSION,
            "parcel": {"area_km2": round(parcel.area_km2, 4), "bbox": list(parcel.bbox)},
            "landcover": {"fractions": {}, "points_used": 0, "points_requested": n_points},
            "trends": raw["trends"],
            "screening": {
                "flags": [],
                "traffic_light": None,
                "traffic_light_note": "Not assigned: no usable satellite data for this parcel.",
                "notes": ["No usable satellite data was found for this parcel and year."],
            },
            "limitations": list(LIMITATIONS),
            "meta": {"year": year, "n_points": n_points},
        }

    water_share = sum(fractions.get(name, 0.0) for name in WATER_CLASSES)
    tree_share = fractions.get(TREE_CLASS, 0.0)

    flags = []
    if water_share >= WATER_FLAG_SHARE:
        flags.append({
            "code": "water_or_wetland_present",
            "detail": f"{water_share:.0%} of sampled points are water, wetland or mangrove",
        })
    if tree_share >= TREE_FLAG_SHARE:
        flags.append({
            "code": "existing_tree_cover",
            "detail": f"{tree_share:.0%} of sampled points are tree cover",
        })

    notes = []
    if points_used < n_points / 2:
        notes.append("Fewer than half of the sample points had usable satellite data; results are less reliable.")

    return {
        "status": "ok",
        "service_version": SERVICE_VERSION,
        "parcel": {"area_km2": round(parcel.area_km2, 4), "bbox": list(parcel.bbox)},
        "landcover": {
            "fractions": fractions,
            "points_used": points_used,
            "points_requested": n_points,
            "source": "Random Forest trained on ESA WorldCover (weak labels)",
        },
        "trends": raw["trends"],
        "screening": {
            "flags": flags,
            "traffic_light": None,
            "traffic_light_note": "Not assigned by the ML module; set by the CCTS rules step.",
            "notes": notes,
        },
        "limitations": list(LIMITATIONS),
        "meta": {"year": year, "n_points": n_points},
    }


def screen_parcel(geojson, year=2024, n_points=DEFAULT_POINTS, model_path=DEFAULT_MODEL_PATH):
    """Screen one parcel. Returns a plain dict ready to send as JSON.

    Raises:
        ParcelValidationError  bad parcel GeoJSON or bad year/n_points (before any satellite call)
        ModelNotAvailableError the trained model file is missing
        MLServiceError         Earth Engine or model inference failed
    """
    parcel = validate_parcel(geojson)
    _check_inputs(year, n_points)

    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelNotAvailableError("The land-cover model is not available on the server.")

    try:
        raw = landcover.screen_land(
            parcel.feature, year=year, n_points=n_points, model_path=model_path
        )
    except Exception as exc:
        # Keep the real error in the server log, but do not expose it to the client.
        logger.exception("Land-cover screening failed")
        raise MLServiceError(
            "Satellite data could not be processed right now. Please try again later."
        ) from exc

    return _build_response(parcel, raw, year, n_points)
