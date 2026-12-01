"""Every tunable value in the ML module, in one place.

Lines marked TEAM CONFIRM are provisional. They are not official CCTS or BEE values.
Change them here only after the team agrees, and mention the change in the commit message.
"""

# ---- Study area and request limits --------------------------------------------------
# TEAM CONFIRM: approximate bounding box of Karnataka, not an official boundary.
# It also catches swapped [latitude, longitude] input.
KARNATAKA_BOUNDS = {"min_lon": 74.0, "max_lon": 78.6, "min_lat": 11.5, "max_lat": 18.5}

# TEAM CONFIRM: parcel size limits in square kilometres.
MIN_AREA_KM2 = 0.01
MAX_AREA_KM2 = 50.0

# Sentinel-2 surface reflectance starts in 2017. TEAM CONFIRM the latest year.
MIN_YEAR = 2017
MAX_YEAR = 2025
DEFAULT_YEAR = 2024

MIN_POINTS = 20
MAX_POINTS = 1000
DEFAULT_POINTS = 200

# ---- Earth Engine data sources -----------------------------------------------------
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
S2_BANDS = ("B3", "B4", "B8")          # green, red, near-infrared (all 10 m)
SCL_BAND = "SCL"                        # Sentinel-2 scene classification band
# SCL classes removed before compositing: 0 no data, 1 saturated, 3 cloud shadow,
# 8 cloud medium, 9 cloud high, 10 thin cirrus.
SCL_BAD_CLASSES = (0, 1, 3, 8, 9, 10)
MAX_CLOUD_PERCENT = 20                  # scene-level pre-filter (TEAM CONFIRM)
SCALE_METERS = 10

# WorldCover is an ImageCollection of 3x3 degree tiles, not a single image.
WORLDCOVER_COLLECTION = "ESA/WorldCover/v200"
WORLDCOVER_YEAR = 2021                  # v200 is a 2021 map; features use DEFAULT_YEAR

# ---- Training -----------------------------------------------------------------------
RANDOM_STATE = 42
MIN_POINTS_PER_CLASS = 5

# ---- Holdout evaluation (spatial split, scored against WorldCover) -------------------------
HOLDOUT_GRID = 6            # the study area is cut into HOLDOUT_GRID x HOLDOUT_GRID square blocks
HOLDOUT_FRACTION = 0.2      # share of blocks held out for evaluation; the rest are for training
HOLDOUT_BUFFER_M = 2000     # training points stay at least this far from held-out blocks
EVAL_MIN_SUPPORT = 5        # a holdout class with fewer reference points is flagged as low support                # TEAM CONFIRM
MIN_CLASSES = 2
MODEL_FORMAT_VERSION = 2   # 2: class-share sample weights
LEGACY_MODEL_FORMAT_VERSIONS = (1,)  # 1: equal class priors. Loads with a legacy mark; retrain to clear it

# ---- Trend analysis -----------------------------------------------------------------
# A yearly slope above this value counts as increasing; below its negative, decreasing. TEAM CONFIRM.
TREND_THRESHOLD = 0.01

# ---- Screening indicators (satellite-based, provisional) -----------------------------
# Shares of sampled points. TEAM CONFIRM all of these.
WETLAND_REVIEW_SHARE = 0.10             # permanent water + herbaceous wetland
WETLAND_FAIL_SHARE = 0.50
MANGROVE_REVIEW_SHARE = 0.05
TREE_REVIEW_SHARE = 0.30
INFO_WATER_FLAG_SHARE = 0.05            # only used for an informational flag
MIN_DATA_COVERAGE = 0.5                 # share of requested points with usable data

# ---- Scoring (provisional) ----------------------------------------------------------
PENALTY_REVIEW = 20                     # per check that needs human review
PENALTY_UNRESOLVED = 0                  # unresolved methodology checks are listed, not scored
GREEN_MIN_SCORE = 80
