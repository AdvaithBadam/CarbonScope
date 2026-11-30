"""CarbonScope ML module.

Public entry point for the backend:

    from carbonscope_ml import screen_parcel
    result = screen_parcel(geojson, year=2024, n_points=200)

See ml/README.md for the request, response and error contract.
"""

from .geojson import ParcelValidationError, validate_parcel
from .landcover import screen_land
from .screening import MLServiceError, ModelNotAvailableError, screen_parcel

__all__ = [
    "screen_parcel",
    "screen_land",
    "validate_parcel",
    "ParcelValidationError",
    "ModelNotAvailableError",
    "MLServiceError",
]
