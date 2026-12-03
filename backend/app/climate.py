"""Regional rainfall context from the NASA POWER climatology point service."""
import json
import math
from urllib.parse import urlencode
from urllib.request import urlopen

from fastapi import HTTPException


def rainfall(geojson):
    from ml.carbonscope_ml import ParcelValidationError, validate_parcel
    try:
        west, south, east, north = validate_parcel(geojson).bbox
    except ParcelValidationError as exc:
        raise HTTPException(400, exc.errors) from None
    query = urlencode(dict(latitude=(south+north)/2, longitude=(west+east)/2, community="AG",
                           parameters="PRECTOTCORR", start=2001, end=2020, format="JSON"))
    url = "https://power.larc.nasa.gov/api/temporal/climatology/point?" + query
    try:
        with urlopen(url, timeout=15) as response:
            data = json.load(response)
        rate = data["properties"]["parameter"]["PRECTOTCORR"]["ANN"]
        units = data["parameters"]["PRECTOTCORR"]["units"].lower()
        if units != "mm/day" or not math.isfinite(rate) or rate < 0:
            raise ValueError("Unusable precipitation rate")
        return {"annual_mm": round(rate*365.25), "period": "2001–2020", "source": url}
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(502, "Regional rainfall could not be retrieved from NASA POWER.") from None
