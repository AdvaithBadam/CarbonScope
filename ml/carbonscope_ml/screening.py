"""Public screening service: the one call the backend makes.

    from carbonscope_ml import screen_land
    result = screen_land(geojson, year=2024, n_points=200)

Steps (each module is called once, no logic is repeated here):
1. geojson.validate_parcel         check the parcel before any satellite call
2. landcover.classify_parcel       Earth Engine sampling, NDVI/NDWI features, Random Forest prediction
3. rules.evaluate_rules            methodology checks, unresolved checks, missing documents
4. scoring.score_screening         green / orange / red and a provisional score
5. description.build_feedback      deterministic, labelled feedback text

Errors (all in carbonscope_ml.errors): ParcelValidationError, ModelNotAvailableError,
ModelFormatError, FeatureMismatchError, MLServiceError. See ml/README.md for HTTP mapping.
"""

import logging
from pathlib import Path

from . import config
from .description import build_feedback
from .errors import (
    FeatureMismatchError,
    MLServiceError,
    ModelFormatError,
    ModelNotAvailableError,
    ParcelValidationError,
)
from .geojson import validate_parcel
from .landcover import classify_parcel
from .landcover.predict import DEFAULT_MODEL_PATH, LEGACY_MODEL_NOTE
from .rules import evaluate_rules
from .scoring import score_screening

logger = logging.getLogger(__name__)

SERVICE_VERSION = "0.2.0"

LIMITATIONS = [
    "Satellite observations cannot establish complete historical eligibility of the parcel.",
    "Historical land-use evidence may be required before the project can proceed.",
    "Only the methodology checks listed in the result are implemented. Other requirements need documents that are not available here.",
    "The land-cover classifier was trained on ESA WorldCover weak labels and has not been field-verified.",
    "Thresholds for indicators, scores and the traffic light are provisional and need team confirmation.",
]

DISCLAIMERS = [
    "This is a pre-eligibility screening, not a validation, verification or certification.",
    "A green result does not mean the parcel is eligible or that carbon credits will be issued.",
    "No official CCTS or BEE eligibility decision is made by this tool.",
]


def _check_inputs(year, n_points):
    errors = []
    if not isinstance(year, int) or isinstance(year, bool) or not config.MIN_YEAR <= year <= config.MAX_YEAR:
        errors.append(f"year must be an integer from {config.MIN_YEAR} to {config.MAX_YEAR}")
    if (not isinstance(n_points, int) or isinstance(n_points, bool)
            or not config.MIN_POINTS <= n_points <= config.MAX_POINTS):
        errors.append(f"n_points must be an integer from {config.MIN_POINTS} to {config.MAX_POINTS}")
    if errors:
        raise ParcelValidationError(errors)


def _screening_flags(landcover):
    fractions = landcover["fractions"]
    water = fractions.get("permanent_water", 0.0) + fractions.get("herbaceous_wetland", 0.0) + fractions.get("mangroves", 0.0)
    tree = fractions.get("tree_cover", 0.0)
    flags = []
    if water >= config.INFO_WATER_FLAG_SHARE:
        flags.append({"code": "water_or_wetland_present",
                      "detail": f"{water * 100:.0f}% of sampled points are water, wetland or mangrove"})
    if tree >= config.TREE_REVIEW_SHARE:
        flags.append({"code": "existing_tree_cover",
                      "detail": f"{tree * 100:.0f}% of sampled points are tree cover"})
    return flags


def _limitations_for(model):
    """The fixed limitations, plus a note when the model is an older format."""
    limitations = list(LIMITATIONS)
    if model.get("legacy"):
        limitations.append(LEGACY_MODEL_NOTE)
    return limitations


def screen_land(geojson, year=config.DEFAULT_YEAR, n_points=config.DEFAULT_POINTS, model_path=None):
    """Screen one parcel and return a plain dict ready to send as JSON.

    Raises:
        ParcelValidationError  bad parcel GeoJSON, year or n_points (before any satellite call)
        ModelNotAvailableError the trained model file is missing
        ModelFormatError / FeatureMismatchError  the model file is not usable; retrain it
        MLServiceError         Earth Engine or model inference failed (details are logged, not returned)
    """
    parcel = validate_parcel(geojson)
    _check_inputs(year, n_points)

    model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not model_path.exists():
        raise ModelNotAvailableError("The land-cover model is not available on the server.")

    try:
        raw = classify_parcel(parcel.feature, year=year, n_points=n_points, model_path=model_path)
    except (ModelNotAvailableError, ModelFormatError, FeatureMismatchError):
        # Model problems are reported as they are: they are not Earth Engine failures.
        raise
    except Exception as exc:
        logger.exception("Land-cover screening failed")
        raise MLServiceError(
            "Satellite data could not be processed right now. Please try again later."
        ) from exc

    landcover = {
        "fractions": raw["landcover"]["fractions"],
        "points_used": raw["landcover"]["points_used"],
        "points_requested": n_points,
        "source": "Random Forest trained on ESA WorldCover (weak labels)",
    }
    trends = raw["trends"]
    rules = evaluate_rules(parcel, landcover)
    scoring = score_screening(rules, landcover)

    status = "ok" if landcover["points_used"] > 0 else "no_satellite_data"
    data_quality = {
        "points_requested": n_points,
        "points_sampled": raw["landcover"]["points_sampled"],
        "points_used": landcover["points_used"],
        "coverage": round(landcover["points_used"] / n_points, 4),
        "year": year,
        "satellite_collection": config.S2_COLLECTION,
    }

    result = {
        "status": status,
        "service_version": SERVICE_VERSION,
        "parcel": {
            "area_km2": round(parcel.area_km2, 4),
            "bbox": list(parcel.bbox),
            "geometry": parcel.feature["geometry"],
        },
        "data_quality": data_quality,
        "landcover": landcover,
        "trends": trends,
        "rules": rules,
        "scoring": scoring,
        "traffic_light": scoring["traffic_light"],
        "screening": {
            "flags": _screening_flags(landcover),
            "notes": [] if status == "ok" else ["No usable satellite data was found for this parcel and year."],
        },
        "limitations": _limitations_for(raw.get("model", {})),
        "disclaimers": list(DISCLAIMERS),
        "meta": {
            "year": year,
            "n_points": n_points,
            "model": raw.get("model", {}),
        },
    }
    result["feedback"] = build_feedback(result)
    return result


def screen_parcel(geojson, year=config.DEFAULT_YEAR, n_points=config.DEFAULT_POINTS, model_path=None):
    """Earlier name for screen_land, kept so existing callers keep working."""
    return screen_land(geojson, year=year, n_points=n_points, model_path=model_path)
