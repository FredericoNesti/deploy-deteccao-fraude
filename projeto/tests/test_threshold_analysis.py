from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from fraud_detection.config import FEATURES
from fraud_detection.threshold_analysis import (
    ALPHA,
    CAPS,
    GRID,
    bootstrap_selection,
    choose_policies,
    holm,
    operating_table,
    paired_test,
    unique_holdouts,
    upper_cp,
)


def test_threshold_includes_equal_scores_and_counts_each_class():
    table = operating_table([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9], np.array([0.5, 0.6]))
    assert table[["fp", "fn", "tp", "tn"]].to_numpy().tolist() == [[1, 0, 2, 1], [0, 1, 1, 2]]
    assert table.iloc[0].precision == pytest.approx(2 / 3)
    assert table.iloc[1].recall == 0.5


def test_holm_retains_original_order_and_is_monotonic():
    np.testing.assert_allclose(holm([0.04, 0.001, 0.03]), [0.06, 0.003, 0.06])
    np.testing.assert_allclose(holm([0.5, 0.5, 1]), [1, 1, 1])


def test_zero_errors_have_positive_exact_upper_bound():
    n = 1000
    assert float(upper_cp(0, n)) == pytest.approx(1 - ALPHA ** (1 / n))
    assert float(upper_cp(n, n)) == 1
    expected = binomtest(3, n, alternative="less").proportion_ci(method="exact").high
    assert float(upper_cp(3, n)) == pytest.approx(expected)


def test_selection_prioritizes_fp_and_requires_multiple_testing_correction():
    labels = np.r_[np.zeros(45000, dtype=int), np.ones(10, dtype=int)]
    scores = np.r_[np.zeros(44999), 0.81, np.full(5, 0.82), np.full(5, 0.2)]
    policies, table = choose_policies(operating_table(labels, scores), 45000)
    assert policies[0]["threshold"] == pytest.approx(0.82)
    assert policies[1]["cap"] == CAPS[0]
    assert policies[1]["threshold"] is None  # Mesmo zero FP não certifica 0,01% na grade.
    for policy in policies[2:]:
        threshold = policy["threshold"]
        assert threshold is not None
        row = table.loc[np.isclose(table.threshold, threshold)].iloc[0]
        suffix = f"{policy['cap']:.4f}"
        assert row[f"p_bonferroni_{suffix}"] <= ALPHA
        assert row["fpr_upper_simultaneous"] <= policy["cap"]
        assert row[f"p_bonferroni_{suffix}"] == pytest.approx(
            min(1, row[f"p_fpr_{suffix}"] * len(GRID) * len(CAPS))
        )


def test_paired_test_uses_discordant_samples_and_correct_direction():
    labels = np.r_[np.zeros(6, dtype=int), np.ones(6, dtype=int)]
    scores = np.full(12, 0.6)
    fp = paired_test(labels, scores, 0.8, 0.5, 0)
    fn = paired_test(labels, scores, 0.8, 0.5, 1)
    assert fp["improved"] == 6 and fp["worsened"] == 0
    assert fp["p_value"] == pytest.approx(1 / 64)
    assert fn["improved"] == 0 and fn["worsened"] == 6
    assert fn["p_value"] == 1
    assert paired_test(labels, scores, 0.5, 0.5, 0)["p_value"] == 1


def test_holdouts_remove_training_and_cross_partition_duplicates():
    def frame(values):
        result = pd.DataFrame([{feature: value for feature in FEATURES} for value in values])
        result["Class"] = 0
        return result

    split = SimpleNamespace(
        train=frame([1]), valid=frame([1, 2, 2, 3]), test=frame([1, 2, 3, 4, 4, 5])
    )
    valid, audit = unique_holdouts(split)
    assert valid.Time.tolist() == [2, 3]
    assert audit.Time.tolist() == [4, 5]


def test_bootstrap_is_reproducible_and_marks_unverifiable_caps():
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.6, 0.9, 0.95]
    first = bootstrap_selection(labels, scores, 20)
    pd.testing.assert_frame_equal(first, bootstrap_selection(labels, scores, 20))
    assert len(first) == 80
    assert first.loc[first.policy == "FP primeiro", "threshold"].notna().all()
    assert first.loc[first.policy != "FP primeiro", "threshold"].isna().all()
