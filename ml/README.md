# ML module (land-cover screening)

Owner: ML member of the team.

This module turns a land parcel (GeoJSON polygon) into:

1. **Land-cover classes** (for example tree cover, water, cropland) from a Random Forest model.
2. **Vegetation and water trends** from NDVI and NDWI time series.

The rest of the app (backend, frontend) only calls one function:

```python
from carbonscope_ml import screen_land

result = screen_land(geojson)
```

## Folder layout

| Folder | Purpose |
|---|---|
| `carbonscope_ml/landcover/` | Sentinel-2 data, NDVI/NDWI features, Random Forest train/predict, evaluation |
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

## Status

Implemented and unit-tested offline (no Earth Engine needed):
- NDVI/NDWI, monthly summaries, trend slope and trend words (`landcover/features.py`)
- Random Forest training, saving, loading, prediction and evaluation (`train.py`, `predict.py`, `evaluate.py`)

- Training pipeline (`landcover/pipeline.py`): samples points, builds features, trains on WorldCover labels, evaluates on hand-checked points, saves the model, and writes a JSON report

Not yet verified against live Earth Engine data (`landcover/sentinel.py`). A trained model file must exist in `ml/models/` before `screen_land` works.

### Train the model

Put your study area in a GeoJSON file (`area.geojson`) and your hand-checked points in a CSV with columns `lon,lat,label`, where `label` is one of the WorldCover names (for example `tree_cover`, `cropland`, `permanent_water`). Then run from `ml/`:

```bash
python -m carbonscope_ml.landcover.pipeline --aoi area.geojson --year 2024 --n-points 500 --checked data/checked_points.csv --report data/last_report.json
```

The model is saved to `ml/models/landcover_rf.joblib`. The report lists how many points were used, the class counts, and the accuracy and Macro-F1 on the hand-checked points.

Run tests from the `ml/` folder:

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```
