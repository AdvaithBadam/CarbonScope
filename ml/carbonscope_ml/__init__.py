"""CarbonScope ML module.

Public entry point for the backend:

    from carbonscope_ml import screen_land
    result = screen_land(geojson)

The function is not implemented yet. See ml/README.md for the plan.
"""

from .landcover import screen_land

__all__ = ["screen_land"]
