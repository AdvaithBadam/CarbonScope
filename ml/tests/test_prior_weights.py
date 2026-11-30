"""Class-share weights for training: the arithmetic, the bias they correct, and the metadata."""

import numpy as np
import pytest

from carbonscope_ml.errors import TrainingDataError
from carbonscope_ml.landcover.predict import class_fractions
from carbonscope_ml.landcover.train import prior_weights, train_model


def test_each_class_weight_sums_to_its_pixel_count():
    y = ["a", "a", "b"]
    weights = prior_weights(y, {"a": 10, "b": 3})
    assert weights.tolist() == pytest.approx([5.0, 5.0, 3.0])
    assert weights[[0, 1]].sum() == pytest.approx(10)
    assert weights[[2]].sum() == pytest.approx(3)


def test_a_class_with_no_pixels_cannot_be_weighted():
    with pytest.raises(TrainingDataError, match="no pixels in the training area"):
        prior_weights(["a", "b"], {"a": 10, "b": 0})


def test_weights_must_match_the_rows():
    X = np.random.default_rng(0).normal(size=(4, 8))
    with pytest.raises(TrainingDataError, match="one sample weight per training row"):
        train_model(X, ["tree_cover", "tree_cover", "permanent_water", "permanent_water"],
                    sample_weight=[1.0, 1.0])


def _overlapping_classes(seed=0):
    """Two land types whose features overlap, so the prior really changes the answer."""
    rng = np.random.default_rng(seed)
    tree = rng.normal(0.55, 0.25, (300, 8))
    water = rng.normal(0.45, 0.25, (300, 8))
    X = np.vstack([tree, water])
    y = ["tree_cover"] * 300 + ["permanent_water"] * 300
    return X, y, rng


def test_area_weights_recover_the_parcel_share_better_than_balanced_weights():
    X, y, rng = _overlapping_classes()
    # The study area is 90% tree cover and 10% water, but the sample is 300 of each.
    available = {"tree_cover": 9000, "permanent_water": 1000}
    weighted = train_model(X, y, random_state=1, sample_weight=prior_weights(y, available))
    balanced = train_model(X, y, random_state=1)

    # A parcel with the same 90/10 mix, drawn from the same two land types.
    parcel = np.vstack([rng.normal(0.55, 0.25, (900, 8)), rng.normal(0.45, 0.25, (100, 8))])
    share_weighted = class_fractions(list(weighted.predict(parcel)))["tree_cover"]
    share_balanced = class_fractions(list(balanced.predict(parcel)))["tree_cover"]

    assert abs(share_weighted - 0.9) < abs(share_balanced - 0.9)
    assert share_weighted > share_balanced


def test_pipeline_records_the_weights_it_used(fake_sentinel, tmp_path):
    from carbonscope_ml.landcover import pipeline
    from helpers import STUDY_AREA

    report = pipeline.run_pipeline(STUDY_AREA, n_points=40, model_path=tmp_path / "m.joblib")
    weighting = report["weighting"]
    assert weighting["class_weight"].startswith("none")
    # The fake map has 140 tree pixels and 60 water pixels; 5 usable rows of each class.
    assert weighting["weight_per_class"] == {"permanent_water": 12.0, "tree_cover": 28.0}
