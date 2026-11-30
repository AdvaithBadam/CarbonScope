# ML module (land-cover screening)

Owner: ML member of the team.

This module turns a land parcel (GeoJSON polygon) into:

1. **Land-cover classes** (for example tree cover, water, cropland) from a Random Forest model.
2. **Vegetation and water trends** from NDVI and NDWI time series.

The backend calls one function:

```python
from carbonscope_ml import screen_parcel

result = screen_parcel(geojson, year=2024, n_points=200)
```

## Folder layout

| Folder | Purpose |
|---|---|
| `carbonscope_ml/geojson.py` | Parcel GeoJSON validation (shape, closed ring, Karnataka bounds, area limits) |
| `carbonscope_ml/screening.py` | `screen_parcel()`: the service the backend calls, and its response shape |
| `carbonscope_ml/landcover/` | Sentinel-2 data, NDVI/NDWI features, Random Forest train/predict, evaluation, training pipeline |
| `carbonscope_ml/rules/` | Owned by another member: CCTS validity checks |
| `carbonscope_ml/description/` | Owned by another member: feedback text |
| `carbonscope_ml/scoring/` | Per-area green/orange/red scores for the map |
| `notebooks/` | Personal experiments (not used by the app) |
| `data/` | gitignored. Downloaded or exported samples |
| `models/` | gitignored. Trained model files (`.joblib`) |

## Data sources

- Sentinel-2 surface reflectance and ESA WorldCover, accessed through Google Earth Engine (Community tier, non-commercial).
- ESA WorldCover is used as **weak labels** for training. About 200 points are checked manually for evaluation.

## Setup

```bash
cd ml
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Earth Engine needs a one-time login: `earthengine authenticate`.

## Service contract for the backend

The backend route (for example `POST /screen`) should:

1. Read the JSON body and pass the parcel to `screen_parcel`. Use `year` and `n_points` only if the request includes them; otherwise use the defaults.
2. Return the dict as JSON with HTTP 200.
3. Map exceptions to HTTP status codes:

| Exception (from `carbonscope_ml`) | HTTP status | Client message |
|---|---|---|
| `ParcelValidationError` | 400 | Use `error.errors` (a list of messages) |
| `ModelNotAvailableError` | 503 | "The land-cover model is not available on the server." |
| `MLServiceError` | 502 | Use the message as-is. The real error is in the server log. |

### Request

```json
{
  "parcel": {
    "type": "Feature",
    "properties": {},
    "geometry": {
      "type": "Polygon",
      "coordinates": [[[75.60, 13.30], [75.61, 13.30], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30]]]
    }
  },
  "year": 2024,
  "n_points": 200
}
```

Rules checked before any satellite call:

- A Feature with a Polygon geometry, or a bare Polygon.
- One outer ring only (no holes). MultiPolygon is not supported yet.
- The ring is closed (first and last positions are equal) and has at least 3 corners.
- Positions are `[longitude, latitude]` numbers inside the Karnataka bounding box (about 74.0 to 78.6 E, 11.5 to 18.5 N). This also catches swapped coordinates.
- Area between 0.01 and 50 km².
- `year` is an integer from 2017 to 2025. `n_points` is an integer from 20 to 1000.

The bounding box, area limits and year range are constants in `geojson.py` and `screening.py`. Confirm them with the team.

### Response (status "ok")

```json
{
  "status": "ok",
  "service_version": "0.1.0",
  "parcel": {"area_km2": 1.2, "bbox": [75.6, 13.3, 75.61, 13.31]},
  "landcover": {
    "fractions": {"tree_cover": 0.62, "cropland": 0.2, "permanent_water": 0.18},
    "points_used": 190,
    "points_requested": 200,
    "source": "Random Forest trained on ESA WorldCover (weak labels)"
  },
  "trends": {"ndvi": "increasing", "ndwi": "stable"},
  "screening": {
    "flags": [
      {"code": "water_or_wetland_present", "detail": "18% of sampled points are water, wetland or mangrove"},
      {"code": "existing_tree_cover", "detail": "62% of sampled points are tree cover"}
    ],
    "traffic_light": null,
    "traffic_light_note": "Not assigned by the ML module; set by the CCTS rules step.",
    "notes": []
  },
  "limitations": [
    "Satellite observations cannot establish complete historical eligibility of the parcel.",
    "Historical land-use evidence may be required before the project can proceed.",
    "This is a pre-eligibility screening, not a validation, verification or certification."
  ],
  "meta": {"year": 2024, "n_points": 200}
}
```

Other values of `status`:

- `"no_satellite_data"`: no sample point had usable satellite data. `fractions` is empty and the trends are `"insufficient_data"`.

Trend values are `"increasing"`, `"stable"`, `"decreasing"` or `"insufficient_data"`.

Flags are provisional, and the thresholds are constants in `screening.py` (water 5%, tree cover 30%). `traffic_light` stays `null` until the CCTS rules module sets it. This module does not assign green, orange or red.

## Train the model

Put your study area in a GeoJSON file (`area.geojson`) and your hand-checked points in a CSV with columns `lon,lat,label`, where `label` is one of the WorldCover names (for example `tree_cover`, `cropland`, `permanent_water`). Then run from `ml/`:

```bash
python -m carbonscope_ml.landcover.pipeline --aoi area.geojson --year 2024 --n-points 500 --checked data/checked_points.csv --report data/last_report.json
```

The model is saved to `ml/models/landcover_rf.joblib`. The report lists how many points were used, the class counts, and the accuracy and Macro-F1 on the hand-checked points.

## Status

Implemented and unit-tested offline (no Earth Engine needed):

- Parcel GeoJSON validation and area check (`geojson.py`)
- NDVI/NDWI, monthly summaries, trend slope and trend words (`landcover/features.py`)
- Random Forest training, saving, loading, prediction and evaluation (`train.py`, `predict.py`, `evaluate.py`)
- Training pipeline with a JSON report (`landcover/pipeline.py`)
- Screening service with validation, error types and the response shape above (`screening.py`)

**Not yet verified against live Earth Engine data** (`landcover/sentinel.py`). Every test replaces the Earth Engine calls with fakes. A trained model file must exist in `ml/models/` before `screen_parcel` works.

**Backend route not in this repo yet.** The `backend/` folder and frontend are not on any branch in this repository. The backend teammate adds the route using the contract above.

Run tests from the `ml/` folder:

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```
