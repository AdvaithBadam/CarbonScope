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

from carbonscope_ml.landcover import sentinel  # noqa: E402
from helpers import monthly_series  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs real Earth Engine access (set CARBONSCOPE_LIVE_EE=1)")


class FakeSentinel:
    """Offline stand-in for the Earth Engine functions in sentinel.py.

    The fake study area is a simulated WorldCover map of `universe_size` pixels. Pixel i has
    the class from worldcover_for_point(i, n) if set, otherwise class_for_point(i, n), and
    None means no WorldCover class. stratified_sample draws up to points_per_class pixels from
    each class, like Earth Engine does, and the satellite profile of each training point
    follows its class, so training data is realistic. Set nan_points to make points have no
    satellite data, and set the *_error attributes to make calls fail.
    """

    UNIVERSE_OFFSET = (1.0, 1.0)   # training points sit away from inference points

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
        self.worldcover_for_point = None   # optional override: f(i, n) -> label or None
        self.universe_size = 200
        self.label_of_point = {}           # training point -> class, filled by stratified_sample

    def _pixel_class(self, i):
        n = self.universe_size
        if self.worldcover_for_point is not None:
            return self.worldcover_for_point(i, n)
        return self.class_for_point(i, n)

    def sample_points(self, geojson, n_points=200, seed=42):
        self.sample_calls += 1
        if self.sample_error is not None:
            raise self.sample_error
        return [(75.6 + i * 1e-4, 13.3 + i * 1e-4) for i in range(n_points)]

    def stratified_sample(self, geojson, points_per_class=5, seed=42):
        self.stratified_calls += 1
        if self.stratified_error is not None:
            raise self.stratified_error
        from carbonscope_ml.landcover.classes import WORLDCOVER_CLASSES
        pixels = {name: [] for name in WORLDCOVER_CLASSES.values()}
        for i in range(self.universe_size):
            label = self._pixel_class(i)
            if label in pixels:
                pixels[label].append(i)
        points, labels = [], []
        dlon, dlat = self.UNIVERSE_OFFSET
        for name, indexes in pixels.items():
            for i in indexes[:points_per_class]:
                point = (75.6 + dlon + i * 1e-4, 13.3 + dlat + i * 1e-4)
                self.label_of_point[point] = name
                points.append(point)
                labels.append(name)
        return points, labels

    def worldcover_pixel_counts(self, geojson):
        from carbonscope_ml.landcover.classes import WORLDCOVER_CLASSES
        counts = {name: 0 for name in WORLDCOVER_CLASSES.values()}
        for i in range(self.universe_size):
            label = self._pixel_class(i)
            if label in counts:
                counts[label] += 1
        return counts

    def point_index_series(self, points, year):
        self.series_calls += 1
        if self.series_error is not None:
            raise self.series_error
        n = len(points)
        names = [self.label_of_point.get(p, self.class_for_point(i, n)) for i, p in enumerate(points)]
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
        n = len(points)
        if self.worldcover_for_point is not None:
            return [self.worldcover_for_point(i, n) for i in range(n)]
        return [self.class_for_point(i, n) for i in range(n)]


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
