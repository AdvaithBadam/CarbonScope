"""Metrics against values worked out by hand, plus the imbalance and baseline cases."""

import pytest

from carbonscope_ml.landcover.metrics import classification_metrics, majority_baseline, share_comparison


def test_hand_worked_example_matches_the_formulas():
    # reference: a a a b   predicted: a a b b
    m = classification_metrics(["a", "a", "a", "b"], ["a", "a", "b", "b"])
    assert m["overall_accuracy"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 2, abs=1e-4)   # 0.8333
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2, abs=1e-4)          # 0.7333
    assert m["per_class"]["a"] == {"precision": 1.0, "recall": 0.6667, "f1": 0.8, "support": 3}
    assert m["per_class"]["b"] == {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 1}
    assert m["confusion_matrix"]["labels"] == ["a", "b"]
    assert m["confusion_matrix"]["counts"] == [[2, 1], [0, 1]]


def test_perfect_prediction_scores_one_everywhere():
    m = classification_metrics(["a", "b", "c"], ["a", "b", "c"])
    assert m["overall_accuracy"] == 1.0
    assert m["balanced_accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_imbalance_hides_in_overall_accuracy_but_not_in_balanced_accuracy():
    y_true = ["a"] * 9 + ["b"]
    m = classification_metrics(y_true, ["a"] * 10)   # always predicts the common class
    assert m["overall_accuracy"] == pytest.approx(0.9)
    assert m["balanced_accuracy"] == pytest.approx(0.5)


@pytest.mark.filterwarnings("ignore:y_pred contains classes not in y_true")
def test_a_predicted_class_missing_from_the_reference_is_listed_and_scores_zero():
    m = classification_metrics(["a", "a"], ["a", "b"])
    assert m["predicted_but_absent_from_reference"] == ["b"]
    assert m["per_class"]["b"]["f1"] == 0.0
    assert m["per_class"]["b"]["support"] == 0


def test_majority_baseline_scores_the_constant_prediction():
    base = majority_baseline(["a", "a", "a", "b"], "a")
    assert base["overall_accuracy"] == pytest.approx(0.75)
    assert base["balanced_accuracy"] == pytest.approx(0.5)
    assert base["predicted_class"] == "a"


def test_share_comparison_matches_the_hand_worked_example():
    # reference shares: a 0.75, b 0.25; predicted shares: a 0.5, b 0.5
    shares = share_comparison(["a", "a", "a", "b"], ["a", "a", "b", "b"])
    assert shares["per_class"]["a"] == {"reference_share": 0.75, "predicted_share": 0.5, "difference": -0.25}
    assert shares["per_class"]["b"] == {"reference_share": 0.25, "predicted_share": 0.5, "difference": 0.25}
    assert shares["total_variation_distance"] == 0.25


def test_identical_shares_have_zero_distance():
    shares = share_comparison(["a", "b", "b", "a"], ["b", "a", "a", "b"])
    assert shares["total_variation_distance"] == 0.0


def test_share_comparison_rejects_empty_input():
    with pytest.raises(ValueError):
        share_comparison([], [])


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError, match="No reference labels"):
        classification_metrics([], [])


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same length"):
        classification_metrics(["a", "b"], ["a"])


def test_same_inputs_give_identical_metrics():
    first = classification_metrics(["a", "b", "b"], ["a", "b", "a"])
    second = classification_metrics(["a", "b", "b"], ["a", "b", "a"])
    assert first == second
