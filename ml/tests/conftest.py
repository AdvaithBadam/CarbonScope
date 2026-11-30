import os
import sys
from pathlib import Path

import numpy as np
import pytest

# Make `import carbonscope_ml` and `import helpers` work from the repo root or from ml/.
ML_DIR = Path(__file__).resolve().parents[1]
for path in (ML_DIR, ML_DIR / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from carbonscope_ml import config  # noqa: E402
from carbonscope_ml.landcover import sentinel  # noqa: E402
from carbonscope_ml.landcover.classes import WORLDCOVER_CLASSES  # noqa: E402
from helpers import monthly_series  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs real Earth Engine access (set CARBONSCOPE_LIVE_EE=1)")


def _pixel_xy(i):
    """Simulated pixel i: a fixed spot inside the test study area (helpers.STUDY_AREA)."""
    return (75.5005 + 0.001 * ((i * 37) % 200), 13.2005 + 0.001 * ((i * 91) % 200))


def _inside(point, polygons, buffer_deg=0.0):
    """True if the point is inside any polygon's bounding box, grown by buffer_deg."""
    lon, lat = point
    for polygon in polygons:
        ring = polygon[0]
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]
        if (min(lons) - buffer_deg <= lon <= max(lons) + buffer_deg
                and min(lats) - buffer_deg <= lat <= max(lats) + buffer_deg):
            return True
    return False


class FakeSentinel:
    """Offline stand-in for the Earth Engine functions in sentinel.py.

    The fake study area has `universe_size` simulated pixels at fixed spots. Pixel i has the
    class from worldcover_for_point(i, n) if set, otherwise class_for_point(i, n); None means
    no WorldCover class. Sampling, pixel counts and labels all read the same pixels, so a point
    keeps the same class everywhere. The satellite profile of a point follows its class.

    Set nan_points to make points have no satellite data, and set the *_error attributes to
    make calls fail. cells / exclude restrict sampling the same way Earth Engine does.
    """

    def __init__(self):
        self.rng = np.random.default_rng(7)
        self.sample_calls = 0
        self.stratified_calls = 0
        self.series_calls = 0
        self.nan_points = set()
        self.sample_error = None
        self.stratified_error = None
        self.series_error = None
        self.labels_error = None
        self.scene_counts_error = None
        self.scene_counts_result = [30] * 12   # scenes per month that pass the filters
        self.class_for_point = lambda i, n: "tree_cover" if i < int(n * 0.7) else "permanent_water"
        self.worldcover_for_point = None       # optional override: f(i, n) -> label or None
        self.universe_size = 200

    # --- the simulated map ----------------------------------------------------------------

    def _universe(self):
        n = self.universe_size
        pixels = []
        for i in range(n):
            if self.worldcover_for_point is not None:
                label = self.worldcover_for_point(i, n)
            else:
                label = self.class_for_point(i, n)
            pixels.append((_pixel_xy(i), label))
        return pixels

    def _region_pixels(self, cells=None, exclude=None):
        buffer_deg = config.HOLDOUT_BUFFER_M / 111000.0
        pixels = []
        for point, label in self._universe():
            if cells is not None and not _inside(point, cells):
                continue
            if exclude and _inside(point, exclude, buffer_deg):
                continue
            pixels.append((point, label))
        return pixels

    # --- functions that replace the Earth Engine calls ------------------------------------

    def sample_points(self, geojson, n_points=200, seed=42, cells=None):
        self.sample_calls += 1
        if self.sample_error is not None:
            raise self.sample_error
        if cells is not None:
            # Uniform random points inside the given cells: the first n pixels in that area.
            inside = [point for point, _ in self._region_pixels(cells=cells)]
            return inside[:n_points]
        return [(75.6 + i * 1e-4, 13.3 + i * 1e-4) for i in range(n_points)]

    def stratified_sample(self, geojson, points_per_class=5, seed=42, cells=None, exclude=None):
        self.stratified_calls += 1
        if self.stratified_error is not None:
            raise self.stratified_error
        pixels = {name: [] for name in WORLDCOVER_CLASSES.values()}
        for point, label in self._region_pixels(cells=cells, exclude=exclude):
            if label in pixels:
                pixels[label].append(point)
        points, labels = [], []
        for name, candidates in pixels.items():
            for point in candidates[:points_per_class]:
                points.append(point)
                labels.append(name)
        return points, labels

    def worldcover_pixel_counts(self, geojson, cells=None, exclude=None):
        counts = {name: 0 for name in WORLDCOVER_CLASSES.values()}
        for _point, label in self._region_pixels(cells=cells, exclude=exclude):
            if label in counts:
                counts[label] += 1
        return counts

    def point_index_series(self, points, year):
        self.series_calls += 1
        if self.series_error is not None:
            raise self.series_error
        mapping = dict(self._universe())
        n = len(points)
        names = [mapping[p] if p in mapping else self.class_for_point(i, n)
                 for i, p in enumerate(points)]
        series = monthly_series(names, self.rng, nan_rows=self.nan_points)
        series["features_returned"] = n   # the fake always returns one feature per point
        return series

    def scene_counts(self, points, year):
        if self.scene_counts_error is not None:
            raise self.scene_counts_error
        return list(self.scene_counts_result)

    def worldcover_labels(self, points):
        if self.labels_error is not None:
            raise self.labels_error
        mapping = dict(self._universe())
        n = len(points)
        out = []
        for i, p in enumerate(points):
            if p in mapping:
                out.append(mapping[p])
            elif self.worldcover_for_point is not None:
                out.append(self.worldcover_for_point(i, n))
            else:
                out.append(self.class_for_point(i, n))
        return out


@pytest.fixture
def fake_sentinel(monkeypatch):
    fake = FakeSentinel()
    monkeypatch.setattr(sentinel, "sample_points", fake.sample_points)
    monkeypatch.setattr(sentinel, "stratified_sample", fake.stratified_sample)
    monkeypatch.setattr(sentinel, "worldcover_pixel_counts", fake.worldcover_pixel_counts)
    monkeypatch.setattr(sentinel, "point_index_series", fake.point_index_series)
    monkeypatch.setattr(sentinel, "worldcover_labels", fake.worldcover_labels)
    monkeypatch.setattr(sentinel, "scene_counts", fake.scene_counts)
    return fake


@pytest.fixture
def trained_model_file(tmp_path):
    """A small saved model bundle trained on the synthetic land types."""
    from helpers import synthetic_training
    from carbonscope_ml.landcover.predict import save_bundle
    from carbonscope_ml.landcover.train import train_model

    X, y = synthetic_training(per_class=40)
    model = train_model(X, y)
    path = tmp_path / "models" / "landcover_rf.joblib"
    save_bundle(model, {"trained_at": "test", "test": True}, path)
    return path


@pytest.fixture
def live_ee_enabled():
    if os.environ.get("CARBONSCOPE_LIVE_EE") != "1":
        pytest.skip("Live Earth Engine test: set CARBONSCOPE_LIVE_EE=1 on a machine with Earth Engine access")
