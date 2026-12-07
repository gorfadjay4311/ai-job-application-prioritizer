"""Fast unit tests for the metric helpers in experiments/pooled_eval.py (no model load)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.pooled_eval import (
    calculate_p12,
    tier_crosstab,
    tier_sort_score,
    weighted_score,
)


def test_p12_counts_labels_two_and_above_in_top_k():
    y_true = np.array([3, 2, 1, 0, 2])
    y_pred = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    # top 3 by score: labels 3, 2, 1 -> two relevant out of k=3
    assert calculate_p12(y_true, y_pred, k=3) == pytest.approx(2 / 3)


def test_p12_divides_by_k_even_when_pool_is_smaller():
    y_true = np.array([3, 3])
    y_pred = np.array([0.5, 0.4])
    assert calculate_p12(y_true, y_pred, k=12) == pytest.approx(2 / 12)


def test_tier_sort_score_orders_tier_before_hybrid():
    jobs = [(2, 0.99), (1, 0.01), (3, 1.0), (1, 0.50), (2, 0.10)]
    order = sorted(jobs, key=lambda j: tier_sort_score(*j), reverse=True)
    expected = sorted(jobs, key=lambda j: (j[0], -j[1]))
    assert order == expected


def test_weighted_score_matches_funnel_weights():
    from jobfeed.funnel import WEIGHTS, hybrid_score

    comps = (0.8, 0.5, 1.0, 0.3)
    w = (WEIGHTS["skill_overlap"], WEIGHTS["semantic"], WEIGHTS["experience"], WEIGHTS["title"])
    assert weighted_score(comps, w) == pytest.approx(hybrid_score(*comps))


def test_tier_crosstab_counts_and_mean_label():
    tiers = [1, 1, 2, 3, 3, 3]
    labels = [3, 1, 2, 0, 0, 1]
    xt = tier_crosstab(tiers, labels)
    assert list(xt.index) == ["Tier 1", "Tier 2", "Tier 3"]
    assert xt.loc["Tier 1", "n"] == 2
    assert xt.loc["Tier 3", "label 0"] == 2
    assert xt.loc["Tier 1", "mean label"] == pytest.approx(2.0)
    assert xt.loc["Tier 3", "mean label"] == pytest.approx(1 / 3, abs=1e-3)
