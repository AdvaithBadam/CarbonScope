"""CarbonScope ML module.

Public entry point for the backend:

    from carbonscope_ml import screen_land
    result = screen_land(geojson, year=2024, n_points=200)

`screen_land` returns the full preliminary screening result: validated parcel, land cover,
NDVI/NDWI trends, methodology checks, missing documents, traffic light, score, feedback and
limitations. See ml/README.md for the request, response and error contract.

`screen_parcel` is the earlier name and is kept as an alias.
"""

from .errors import (
    EarthEngineError,
    FeatureMismatchError,
    MLServiceError,
    ModelFormatError,
    ModelNotAvailableError,
    ParcelValidationError,
    TrainingDataError,
)
from .geojson import validate_parcel
from .screening import screen_land, screen_parcel

__all__ = [
    "screen_land",
    "screen_parcel",
    "validate_parcel",
    "ParcelValidationError",
    "ModelNotAvailableError",
    "ModelFormatError",
    "FeatureMismatchError",
    "TrainingDataError",
    "EarthEngineError",
    "MLServiceError",
]
