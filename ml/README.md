# CarbonScope ML module

Preliminary, pre-eligibility screening of an afforestation or reforestation parcel in Karnataka under BEE methodology BM FR05.002. Owner: ML member of the team.

The module takes a parcel as GeoJSON and returns one result that combines:

- land-cover shares from a Random Forest model trained on satellite data,
- vegetation (NDVI) and water (NDWI) trends,
- methodology checks taken from the BM FR05.002 text,
- documents still missing,
- a green / orange / red preliminary traffic light and score,
- labelled feedback text, limitations and disclaimers.

**This is not an eligibility decision and not a carbon-credit approval.** A green result only means the parcel passed the automated satellite screen.

## Public interface

The backend calls one function:

```python
from carbonscope_ml import screen_land

result = screen_land(geojson, year=2024, n_points=200)
```

| Argument | Default | Meaning |
|---|---|---|
| `geojson` | required | A GeoJSON Feature or Polygon (see "Input") |
| `year` | 2024 | Calendar year of satellite data, 2017 to 2025 |
| `n_points` | 200 | Random sample points in the parcel, 20 to 1000 |
| `model_path` | `ml/models/landcover_rf.joblib`, or the path in the `CARBONSCOPE_MODEL_PATH` environment variable | Trained model bundle |

`screen_parcel` is the earlier name and is kept as an alias.

It raises these errors (all importable from `carbonscope_ml`):

| Exception | Meaning | HTTP status for the backend |
|---|---|---|
| `ParcelValidationError` | Bad GeoJSON, year or point count. `error.errors` lists each problem | 400 |
| `ModelNotAvailableError` | The model file does not exist. Train it first | 503 |
| `ModelFormatError` | The model file is damaged or not a CarbonScope bundle. Retrain | 503 |
| `FeatureMismatchError` | The model was trained with different features. Retrain | 503 |
| `MLServiceError` | Earth Engine or model inference failed. The message is safe to show | 502 |

Earth Engine details are written to the server log and never returned to the client.

## Input

```json
{
  "type": "Feature",
  "properties": {},
  "geometry": {
    "type": "Polygon",
    "coordinates": [[[75.60, 13.30], [75.61, 13.30], [75.61, 13.31], [75.60, 13.31], [75.60, 13.30]]]
  }
}
```

Rules checked before any satellite call:

- A Feature with a Polygon geometry, or a bare Polygon. MultiPolygon is not supported yet.
- One outer ring only. Holes are rejected.
- The ring is closed (first and last position equal) and has at least 3 corners.
- Positions are `[longitude, latitude]` numbers.
- Every position is inside the Karnataka bounding box (about 74.0 to 78.6 E, 11.5 to 18.5 N). Swapped `[latitude, longitude]` input fails this check.
- Area between 0.01 and 50 km².

Self-intersecting rings are not checked yet.

## Output

```json
{
  "status": "ok",
  "service_version": "0.2.0",
  "parcel": {"area_km2": 1.2, "bbox": [75.6, 13.3, 75.61, 13.31], "geometry": {"type": "Polygon", "coordinates": [[...]]}},
  "data_quality": {
    "points_requested": 200, "points_sampled": 200, "points_used": 190,
    "coverage": 0.95, "year": 2024, "satellite_collection": "COPERNICUS/S2_SR_HARMONIZED"
  },
  "landcover": {
    "fractions": {"tree_cover": 0.62, "cropland": 0.20, "permanent_water": 0.18},
    "points_used": 190, "points_requested": 200,
    "source": "Random Forest trained on ESA WorldCover (weak labels)"
  },
  "trends": {
    "ndvi": "increasing", "ndwi": "stable",
    "ndvi_slope_per_year": 0.02, "ndwi_slope_per_year": 0.0,
    "ndvi_mean": 0.55, "ndwi_mean": -0.3
  },
  "rules": {
    "overall": "review",
    "passes_implemented_checks": false,
    "passed_checks": ["scope.karnataka"],
    "failed_checks": [],
    "review_checks": ["methodology.not_wetland", "screening.existing_tree_cover"],
    "unresolved_checks": ["methodology.soil_disturbance", "methodology.tools", "methodology.additionality", "team.historical_evidence"],
    "checks": [{"id": "...", "title": "...", "kind": "...", "status": "pass|fail|review|unresolved", "explanation": "...", "basis": "...", "reference": "...", "evidence": {}}],
    "missing_requirements": [{"id": "doc.additionality", "description": "...", "reference": "...", "source": "methodology"}],
    "methodology_references": ["BM FR05.002 para 6 ...", "..."],
    "limitations": ["..."]
  },
  "scoring": {
    "traffic_light": "orange", "label": "...", "score": 60, "summary": "...",
    "reasons": [{"check_id": "...", "status": "review", "text": "..."}],
    "basis": "Provisional rules ...", "provisional": true,
    "green_means": "Passed the automated satellite screen only. Not eligibility and not credit issuance."
  },
  "traffic_light": "orange",
  "screening": {"flags": [{"code": "existing_tree_cover", "detail": "62% of sampled points are tree cover"}], "notes": []},
  "limitations": ["..."],
  "disclaimers": ["..."],
  "feedback": {"summary": "...", "sections": [{"heading": "...", "basis": "...", "lines": ["..."]}], "text": "..."},
  "meta": {"year": 2024, "n_points": 200, "model": {"trained_at": "...", "classes": ["..."]}}
}
```

Other values of `status`:

- `"no_satellite_data"`: no sample point had usable data. `landcover.fractions` is empty, the trends are `"insufficient_data"`, and the traffic light is orange.

Trend values: `"increasing"`, `"stable"`, `"decreasing"`, `"insufficient_data"`.
Rule statuses: `pass`, `fail`, `review` (a person must look), `unresolved` (cannot be checked from satellite data or the documents here).

### How to read the traffic light

| Light | When it is given | What it means |
|---|---|---|
| Red | An implemented check fails. Only the wetland indicator can fail | The parcel does not meet the screen's wetland check. A person should review it |
| Orange | Any check needs review, data coverage is too low, or the score is below the green minimum | More information or review is needed. This is not a rejection |
| Green | No check needs review, data coverage is adequate, and the score is at or above the green minimum | Passed the automated satellite screen only. The missing documents are still required |

Green never means eligible or certain to receive credits. The result always includes the limitations and disclaimers.

## Module layout

| Path | Responsibility |
|---|---|
| `pyproject.toml` | Package definition, used by `pip install ./ml` |
| `carbonscope_ml/__init__.py` | Public exports |
| `carbonscope_ml/screening.py` | `screen_land()`: runs all steps below in order and assembles the result |
| `carbonscope_ml/geojson.py` | Parcel validation, area, bounding box |
| `carbonscope_ml/errors.py` | Exception types |
| `carbonscope_ml/config.py` | Every threshold and data-source setting, with `TEAM CONFIRM` markers |
| `carbonscope_ml/landcover/` | Earth Engine access, features, training, evaluation, saving/loading, prediction |
| `carbonscope_ml/rules/` | Methodology checks (`checks.py`), verified clause references (`references.py`) |
| `carbonscope_ml/scoring/` | Traffic light and score from the rule results |
| `carbonscope_ml/description/` | Deterministic feedback text with a basis label per section |
| `tests/` | Offline tests and one live Earth Engine test file |

### Land-cover submodules

| File | What it does |
|---|---|
| `sentinel.py` | The only Earth Engine code. Stratified WorldCover training samples, random inference points, Sentinel-2 monthly NDVI/NDWI with cloud masking, WorldCover labels |
| `features.py` | NDVI, NDWI, monthly summaries, trend slope, `build_feature_matrix()` (used by training and inference) |
| `train.py` | Training-data validation, class-share sample weights (`prior_weights`) and Random Forest training |
| `split.py` | Spatial block split for the holdout evaluation (seeded; held-out blocks, training buffer) |
| `metrics.py` | Overall accuracy, balanced accuracy, macro F1, per-class precision/recall/F1, confusion matrix, majority baseline |
| `holdout.py` | Holdout evaluation against WorldCover: JSON report and Markdown summary |
| `evaluate.py` | Accuracy, Macro-F1, and per-class precision, recall and F1 |
| `predict.py` | Save and load the model bundle, feature-order check, prediction |
| `pipeline.py` | End-to-end training command with a report |
| `classes.py` | WorldCover code to class name mapping |

### Satellite data (`sentinel.py`)

- Collection: `COPERNICUS/S2_SR_HARMONIZED`, calendar year, scenes under 20% cloud.
- Cloud mask: SCL classes 0, 1, 3, 8, 9 and 10 (no data, saturated, cloud shadow, cloud, cirrus) are removed.
- Scaling: band values are divided by 10000. No BOA offset is added, because the HARMONIZED collection already shifts newer scenes into the same range as older ones.
- Scenes: only scenes that overlap the sample points' area are used (`filterBounds`), so each monthly median covers a small set of scenes.
- Composite: one median per calendar month. A month with no usable scene is fully masked, so it returns NaN instead of failing the request.
- Masked months are filled with the marker −2 before sampling, because Earth Engine drops a sample point whose any band is masked. The marker is turned back into NaN after sampling. Missing months are never filled with a value.
- Indices: NDVI = (B8 − B4)/(B8 + B4); NDWI = (B3 − B8)/(B3 + B8). Scale 10 m.
- Labels: `ESA/WorldCover/v200` is an ImageCollection of tiles. The module keeps the tiles that touch the sample points (`filterBounds`), joins them with `mosaic()`, and reads the `Map` band. This is a 2021 map used with later satellite years. The training report records this.

## Features

For each sample point there are 8 features, always in this order:

`ndvi_mean, ndvi_min, ndvi_max, ndvi_slope, ndwi_mean, ndwi_min, ndwi_max, ndwi_slope`

Mean, min and max come from the 12 monthly values. The slope is a straight-line fit, in change per year. Missing months are skipped. A point with no data at all gives NaN features and is not used.

## Install

Requires Python 3.11 or later. The offline tests were run on Python 3.11 and 3.13 in clean environments.

Two ways to install, depending on who uses the module:

**Working on the ML code (training, tests):** run from the `ml/` folder.

```bash
cd ml
pip install -r requirements.txt
```

**Backend or any other project that only imports the module:**

```bash
pip install ./ml
```

A regular install copies the package into the Python environment. The trained model file is then not inside the installed package, so set its location explicitly:

```bash
export CARBONSCOPE_MODEL_PATH=/absolute/path/to/landcover_rf.joblib
```

Use `pip install -e ./ml` instead if the backend should use the model in `ml/models/` directly.

## Earth Engine setup

Run once on the machine that runs the module:

```bash
earthengine authenticate
earthengine set_project <your-project-id>
```

The project can also be set with the environment variable `EE_PROJECT`. If Earth Engine cannot start, the error says what to run. Nothing is retried silently.

Earth Engine Community tier is for non-commercial use only.

## Training

Training uses ESA WorldCover as the labels (weak labels), with the training points chosen per class. Hand-checked points are optional and are used only for evaluation.

### How training points are chosen

Uniform random points almost never land on rare classes. In one run of 500 random points, `herbaceous_wetland` got a single point, which is below the minimum of 5, so training stopped. Training therefore uses a stratified sample: Earth Engine draws pixels from the WorldCover map for each class in the study area, and each class gets the same number of points.

- Points per class = `--n-points` divided by the 11 WorldCover classes, rounded down, and never below 5 (`MIN_POINTS_PER_CLASS`). With the default of 500, each class asks for 45 points, so the total is at most 495. With a small request such as 40, every class still asks for 5, so the total can be 55.
- Each class gives up to its quota. If a class has fewer pixels in the area, it gives all of them and no more. No point is copied or made up, and a pixel is never kept twice.
- The minimum is not lowered. A class with fewer usable points than the minimum still stops training, and the error shows the table below.
- Inference is different: when a parcel is screened, the module still uses uniform random points inside the parcel, because that is what the land-cover shares describe.

1. Save the study area as GeoJSON, for example `area.geojson`. It can be larger than one parcel.
2. Optional: create `data/checked_points.csv` with the columns `lon,lat,label`. `label` must be one of the WorldCover class names: `tree_cover`, `shrubland`, `grassland`, `cropland`, `built_up`, `bare_sparse`, `snow_ice`, `permanent_water`, `herbaceous_wetland`, `mangroves`, `moss_lichen`.
3. From `ml/`, run:

```bash
python -m carbonscope_ml.landcover.pipeline --aoi area.geojson --year 2024 --n-points 500 --checked data/checked_points.csv --report data/last_report.json
```

To see where satellite data is lost, without training or saving a model, run the same command with `--diagnose`:

```bash
python -m carbonscope_ml.landcover.pipeline --aoi area.geojson --year 2024 --n-points 500 --diagnose
```

It prints, for example:

- points sampled, and how many sample values Earth Engine returned,
- how many points have complete features, and why each discarded point was dropped (for example, "no NDVI value in any month" or "only one month with NDWI"),
- valid NDVI and NDWI counts for each month,
- Sentinel-2 scenes per month after the date, cloud and location filters,
- a "Likely cause" line.

### Per-class sample counts

Every run reports one row per WorldCover class, in the log, in the `--diagnose` output, and in the saved report (`class_sample_counts`):

```
Land-cover sample counts (requested per class: 45, minimum usable per class: 5):
  tree_cover: available 4200 pixels, sampled 45, complete features 45, ok
  herbaceous_wetland: available 1 pixels, sampled 1, complete features 1, too_few  too few usable points: use a larger study area or more points
  moss_lichen: available 0 pixels, sampled 0, complete features 0, absent  no pixels of this class in the study area (WorldCover 2021)
```

- `available`: the exact number of WorldCover pixels of the class in the study area. This is a full count of the map, not a sample, so it shows whether the sample could have found enough points.
- `requested`: the per-class quota.
- `sampled`: points Earth Engine returned for the class.
- `complete features`: those points that also have complete satellite features and are used for training.
- `status`: `ok`, `too_few` (fewer than 5 usable points), or `absent` (no pixels of the class in the area).

How to read a `too_few` row:

- If `available` is below 5, the study area does not contain enough of that class. Expand the study area (see below); the minimum is not lowered.
- If `available` is 5 or more but `sampled` is far lower, the sampler returned fewer pixels than the area has. The row is marked `sample returned fewer pixels than the area has`, and this is a fault to report, not a study-area limit.
- If `sampled` is 5 or more but `complete features` is lower, the satellite data is missing for those points. Use the satellite diagnostics above the table to see why.

Absent classes are not an error. They are listed in `classes_absent_from_study_area` and left out of training. The report also carries plain-language `warnings`. If `herbaceous_wetland` is absent, the warning says that the model cannot predict wetland, so the wetland screening check can miss it in a parcel. Do not treat a model trained without wetland as covering wetland parcels.

A class that is present but has too few usable points stops training, and the error shows the table.

### How the training rows are weighted

The stratified sample has the same number of points for every class, so on its own it would tell the model that rare classes are as common as abundant ones. The land-cover shares reported for a parcel would then be inflated for rare classes. To prevent this, every training row is weighted by its class: the class's WorldCover pixel count in the area divided by its number of usable rows. Each class then carries its real share of the study area. The forest is not also class-balanced, so the weights are the only adjustment (`class_weight=None`, recorded in the bundle under `weighting`).

**Models trained before this change still load, but they are marked as legacy.** Their parcel shares used equal class priors, so `screen_land()` labels the result as legacy and adds a limitation. Retraining removes the mark.

### Holdout evaluation (the measured accuracy)

The evaluation answers one question: how well does the model agree with WorldCover on areas it has not seen? It is run separately from training:

```bash
python -m carbonscope_ml.landcover.holdout --aoi karnataka-study-area.geojson --year 2024 --n-points 500 --report data/holdout_evaluation.json
```

It writes `data/holdout_evaluation.json` (all numbers) and `data/holdout_evaluation.md` (a readable summary), and prints the summary.

How the split works:

- The study area's bounding box is cut into `HOLDOUT_GRID` x `HOLDOUT_GRID` blocks (6 x 6). A seeded random 20% of the blocks are held out (`HOLDOUT_FRACTION`). The same seed always gives the same blocks.
- A model is trained only on points outside the held-out blocks, with `HOLDOUT_BUFFER_M` (2 km) kept clear of every held-out block. No training point is inside a held-out block or its buffer. The run checks this in the tests.
- Two held-out sets are scored:
  - **natural**: uniform random points in the held-out blocks. Its class shares match the area, so its overall accuracy describes the area.
  - **stratified**: up to half the per-class quota of WorldCover pixels per class. It is balanced, so rare classes have enough points to score, but its overall accuracy does not describe the area. Use balanced accuracy and per-class scores with it.
- A baseline that always predicts the most common training class is reported next to each set, so an accuracy number can be judged against what doing nothing would score.

What the report contains: overall accuracy, balanced accuracy, macro F1, per-class precision, recall, F1 and support, the confusion matrix, the land-cover share comparison (the WorldCover share and the predicted share of each class on the natural holdout, with a total variation distance; this is what a parcel result reports), the classes absent from the study area, the training area and the held-out blocks, and warnings. Classes with fewer than `EVAL_MIN_SUPPORT` (5) reference points are flagged as unreliable.

**What the numbers mean.** They measure agreement with ESA WorldCover 2021, which is a weak label and not field-verified. They do not measure accuracy against real-world land cover. The satellite features are from the year given with `--year` (2024 by default), so part of any disagreement comes from land-cover change between 2021 and 2024. The summary repeats both points.

**Land-cover shares.** A parcel's shares are counts of hard predictions on random points. Where classes overlap, hard counts can be biased toward the most common class: on a synthetic check with overlapping classes, a 90% tree parcel was reported as 98% even with the area weights. The share comparison in the holdout report measures this bias on real data. Until that report shows small differences, treat the parcel shares as rough estimates.

**Known limits of this split.** A single seeded split gives a single estimate. Repeat with other `--seed` values to see how much the numbers move. Points near the edge of a held-out block can still look like points on the other side, although the buffer reduces this. The saved production model is trained on the whole study area, so these numbers describe the holdout model, not the saved one.

Hand-checked points (`--checked`) are still evaluated by the training pipeline, but they are not spatially separated from training points. Treat those numbers as a quick check, and use the holdout report for the measured accuracy.

To make the study area bigger, redraw `area.geojson` to cover a larger part of the same region. Choose an area that contains the classes that are too small, for example a wider area around the reservoirs or coastal wetlands. Re-run `--diagnose` first to confirm that `available` reaches at least 5 for each class you need.

The same report is written to the log during training. If no point has complete features, training stops and the error includes the same report. Nothing is filled in to get around it.

Training stops with a clear error instead of training on bad data:

- no land-cover pixels in the study area (no WorldCover class found; the error shows the table),
- an unknown label in the checked CSV, or a malformed CSV,
- fewer than 2 classes with usable points,
- any class present in the study area with fewer than 5 usable points (the error shows the per-class table),
- any point with a year outside 2017 to 2025.

The run uses a fixed random seed (42) for the stratified sample and the forest, so the same inputs and the same Earth Engine data give the same model. Earth Engine data can change over time, so retrain only when the inputs change.

## Saved model and how it is loaded

The model is saved to `ml/models/landcover_rf.joblib` by default. Use `--model <path>` on the command line, or `CARBONSCOPE_MODEL_PATH` when the backend loads it. The model is a bundle with:

- `format_version` (1),
- `model`: the fitted Random Forest,
- `feature_names`: the 8 feature names in training order,
- `classes`: the class names,
- `metadata`: when it was trained, the study area, the year, class counts, the seed, the data sources, library versions, and the evaluation.

A JSON copy of the metadata is written next to it: `landcover_rf.metadata.json`.

Loading (`predict.load_bundle`) fails with a clear error if the file is missing, damaged, from an unsupported format version, or built with different feature names. Format 1 bundles load with a legacy mark (see below). Prediction always builds features with the same function as training.

Models trained before version 0.2.0 do not have this bundle format and must be retrained.

Bundle format version 2 adds the class-share weights. Version 1 bundles still load, after checking that their Random Forest has the current feature count and class list. They are marked `legacy` in `meta.model` of the screening result, and the result's limitations say they were trained with equal class priors. Retraining replaces the mark.

## Evaluation

The measured accuracy comes from the spatial holdout evaluation (see "Holdout evaluation" under Training). The training pipeline also scores the hand-checked CSV when one is given. Those numbers are reported as `evaluation` in the saved metadata, with `classes_unseen_in_training` for classes that appear in the checked points but not in training. The report does not invent numbers: if there is no checked CSV, `evaluation` is `null`.

## Tests

```bash
cd ml
pip install -r requirements-dev.txt
python -m pytest tests
```

All tests run offline except those in `tests/test_live_ee.py`, which are skipped unless you set `CARBONSCOPE_LIVE_EE=1` on a machine with Earth Engine access. Earth Engine calls in the other tests are replaced with fakes or mocks.

The live tests check: Earth Engine starts, random points fall inside the area, the stratified sample has no duplicate points and at most the quota per class, the monthly series has the right shape, WorldCover labels are known classes, features are mostly complete, and the saved model screens a small area end to end.

## Rules and methodology references

Every rule cites a clause checked against the PDFs in `rag/data/pdf/`:

- BM FR05.002 para 6 and 7(a): wetland land is excluded.
- BM FR05.002 para 7(b): soil disturbance of at most 10% on organic or high-SOC land.
- BM FR05.002 para 8 and section 3.4: the adopted tools BM-T-AR-001 to BM-T-AR-006 also apply.
- BM FR05.002 para 12: baseline and additionality, through BM-T-AR-001.
- BM FR05.002 para 13(a) and (b): stratification by vegetation and crown cover, and the planting or management plan.
- BM FR05.002 para 22(a) and 23: monitoring plan and record keeping.
- BM FR05.002 para 24: forest inventory practices in the project design document.
- BM FR05.002 para 25 and 26: precision and data requirements, through BM-T-AR-004.
- BM FR05.001 para 6 and 7(a): degraded mangrove habitats, which fall under a different methodology.

Not verified in the documents available here, so they are reported as unresolved or as team requirements:

- the BEE definitions of "wetland" and "forest" (neither was found in the PDFs),
- the historical-eligibility test (the team requires historical evidence; no methodology clause was found for it),
- the content of the tools BM-T-AR-001 to BM-T-AR-006, which are not in this repository.

## Scoring

Scores and traffic lights come from `scoring/__init__.py` and the constants in `config.py`:

- Red: any implemented check fails.
- Orange: any check needs review, data coverage is below 50%, or the score is below 80.
- Green: otherwise.
- Score: starts at 100, minus 20 for each review, minus 0 for each unresolved check. Unresolved checks are listed as reasons but do not lower the score.

## Thresholds and rules that need team confirmation

All of these are in `carbonscope_ml/config.py` and marked `TEAM CONFIRM`. They are provisional and are not official CCTS or BEE values.

| Setting | Current value | Why it needs confirmation |
|---|---|---|
| `KARNATAKA_BOUNDS` | 74.0–78.6 E, 11.5–18.5 N | Approximate box, not the official boundary |
| `MIN_AREA_KM2` / `MAX_AREA_KM2` | 0.01 / 50 | Parcel size limits |
| `MIN_YEAR` / `MAX_YEAR` | 2017 / 2025 | Satellite years allowed |
| `WETLAND_REVIEW_SHARE` / `WETLAND_FAIL_SHARE` | 10% / 50% | Share of water and wetland points. The BEE wetland definition is not in the documents |
| `MANGROVE_REVIEW_SHARE` | 5% | Share of mangrove points that triggers a review under BM FR05.001 |
| `TREE_REVIEW_SHARE` | 30% | Team heuristic. The methodology text does not define a forest threshold |
| `MIN_DATA_COVERAGE` | 50% | Share of sample points with usable data |
| `PENALTY_REVIEW` / `PENALTY_UNRESOLVED` | 20 / 0 | Score penalties |
| `GREEN_MIN_SCORE` | 80 | Minimum score for green |
| `MIN_POINTS_PER_CLASS` | 5 | Training samples required per class |
| `TREND_THRESHOLD` | 0.01 per year | Slope that counts as increasing or decreasing |
| `MAX_CLOUD_PERCENT` | 20 | Scene-level cloud pre-filter |

The team also needs to decide these items:

- whether an unresolved methodology check should lower the score,
- whether the historical-evidence requirement has a verified methodology clause,
- whether the study area for training can be larger than the 50 km² limit for parcels (training does not apply the parcel limit).

## Known limitations

- The live Earth Engine path was not run in the development environment, because it has no credentials. Run the live tests on a machine with access before relying on the results.
- The land-cover model is trained on ESA WorldCover 2021 labels and used with later satellite years. It has not been checked against field data unless hand-checked points are supplied. The holdout evaluation measures agreement with WorldCover, not real-world accuracy.
- Training points are weighted to the study area's class shares. If a class has very few pixels in the area, its weight per point is large and its recall may still be low; check the per-class scores in the holdout report.
- A class absent from the training area cannot be predicted, so a parcel with that land type can be misclassified. The wetland screening check depends on `herbaceous_wetland`; see the warnings in the training report.
- The model is trained on a class-balanced sample, so its class probabilities are not the real-world class shares. Parcel shares come from uniform random points in the parcel and are shares of sample points, not an exact area measurement.
- The number of training points is about `--n-points`, not exactly. Classes with few pixels in the study area contribute fewer points.
- Only the methodology checks in `rules/checks.py` are implemented. Most BM FR05.002 requirements depend on documents not in this repository.
- Self-intersecting polygons and MultiPolygon parcels are not supported.
- The module does not check land tenure or ownership.
- This is a screening aid. Its output cannot establish historical eligibility.

## Changes from the previous version

- `screen_land` now returns the full result described above. Earlier, `screen_land` was the land-cover-only function. That function is now `carbonscope_ml.landcover.classify_parcel`.
- `screen_parcel` still works and returns the same full result.
- The traffic light is also returned at the top level as `traffic_light`. `screening.flags` and `screening.notes` are kept.
- The model file is a bundle (see "Saved model"). Models saved before the bundle format must be retrained. Format 1 bundles still load, marked as legacy.
- Exceptions moved to `carbonscope_ml/errors.py`. The names are unchanged and still importable from `carbonscope_ml`.
- Added `pyproject.toml`, so the package can be installed with `pip install ./ml`.
- Added the `CARBONSCOPE_MODEL_PATH` environment variable for the model location.
- The training command creates the `--report` folder if it does not exist, and stops with a clear message when the `--checked` file is missing.
- Earth Engine drops a sample point when any of its bands is masked. Masked months are now marked before sampling and read back as NaN, so one cloudy month no longer removes a whole point.
- Satellite scenes are limited to the sample points' area, and the Sentinel-2 values are scaled without a second offset.
- Added the `--diagnose` command and the satellite diagnostics in the report and in the error for empty training data.
- Training rows are weighted to the study area's class shares. Earlier models used equal class priors (stratified sample plus `class_weight="balanced"`), which inflated the parcel shares for rare classes. Format 1 models still load but are marked legacy; retrain to remove the mark.
- Added the spatial holdout evaluation (`landcover/holdout.py`): held-out blocks, a training buffer, and scores against WorldCover with JSON and Markdown reports.
- Earth Engine helpers accept held-out blocks (`cells`) and an exclusion zone (`exclude`), used only by the holdout evaluation. Calls without them are unchanged.
- Training points are now chosen per WorldCover class (stratified sampling) instead of uniform random points, so rare classes such as `herbaceous_wetland` can reach the minimum. The minimum of 5 points per class is unchanged. Parcel screening still uses uniform random points.
- The report and the error messages show the sample count for every class, and absent classes are named.

## Status

Implemented and tested offline. The offline tests pass in fresh environments on Python 3.11 and 3.13, and a regular install was checked from a copy of the package.

Still open:

- the live Earth Engine run (`tests/test_live_ee.py`), which needs credentials,
- training the first model on real data, so `ml/models/landcover_rf.joblib` exists,
- the team confirmations listed above.
