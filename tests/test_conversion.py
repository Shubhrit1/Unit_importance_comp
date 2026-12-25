"""Tests for unit conversion, injection, and the moment formula."""

from __future__ import annotations

import numpy as np
import pandas as pd

from heart_units.constants import BP_KPA_PER_MMHG, CHOL_MGDL_PER_MMOL, LB_PER_KG, VARIABLES
from heart_units.convert import apply_automatic, apply_decisions, post_fix_metrics
from heart_units.corrupt import inject_unit_errors
from heart_units.detect import DetectionResult
from heart_units.theory import population_moments, theoretical_moments


def _result(actions, values, spec) -> DetectionResult:
    actions = np.array(actions, dtype=object)
    suggested = np.full(len(actions), np.nan)
    for index, action in enumerate(actions):
        if action in {"auto", "review"}:
            suggested[index] = values[index] / spec.factor
    return DetectionResult(
        action=actions,
        flag=np.array([action != "keep" for action in actions]),
        rule=np.array(["test_rule"] * len(actions), dtype=object),
        reason=np.array(["test reason"] * len(actions), dtype=object),
        range_class=np.array(["alternate"] * len(actions), dtype=object),
        suggested_value=suggested,
        reference_median=200.0,
        reference_suspect=False,
        site_vote={},
        site_median={},
        mixture_fitted=False,
        mixture_separation=None,
        mixture_expected=None,
        mixture_weight=None,
    )


def test_factors_match_the_brief():
    assert VARIABLES["chol"].factor == 1.0 / CHOL_MGDL_PER_MMOL
    assert CHOL_MGDL_PER_MMOL == 38.67
    assert VARIABLES["trestbps"].factor == BP_KPA_PER_MMHG
    assert BP_KPA_PER_MMHG == 0.133322
    assert VARIABLES["weight_kg"].factor == LB_PER_KG
    assert LB_PER_KG == 2.20462


def test_conversion_round_trip():
    chol = np.array([126.0, 240.0, 564.0])
    bp = np.array([94.0, 120.0, 200.0])
    weight = np.array([48.0, 82.5, 125.0])
    assert np.allclose(chol * VARIABLES["chol"].factor / VARIABLES["chol"].factor, chol)
    assert np.allclose(bp * VARIABLES["trestbps"].factor / VARIABLES["trestbps"].factor, bp)
    assert np.allclose(weight * LB_PER_KG / LB_PER_KG, weight)
    assert np.isclose(240.0 / 38.67, 240.0 * VARIABLES["chol"].factor)
    assert np.isclose(120.0 * 0.133322, 120.0 * VARIABLES["trestbps"].factor)


def test_theoretical_moments_match_the_stated_formula():
    mean_hat, variance_hat, second_hat = theoretical_moments(100.0, 10000.0, 0.5, 2.0)
    assert mean_hat == 150.0
    assert second_hat == 25000.0
    assert variance_hat == 2500.0


def test_random_injection_matches_realized_fraction_and_does_not_mutate():
    frame = pd.DataFrame(
        {
            "chol": [0.0, 200.0, 210.0, 220.0, 230.0, np.nan, 240.0, 250.0, 260.0, 270.0],
            "site": ["A"] * 10,
        }
    )
    before = frame["chol"].copy()
    first = inject_unit_errors(frame, "chol", 50, "random_row", seed=11)
    second = inject_unit_errors(frame, "chol", 50, "random_row", seed=11)
    assert frame["chol"].equals(before)
    eligible = np.isfinite(before.to_numpy(dtype=float)) & (before.to_numpy(dtype=float) > 0)
    assert first.n_changed == int(round(eligible.sum() * 0.5))
    assert np.array_equal(first.mask, second.mask)
    assert np.allclose(first.values[first.mask], before.to_numpy(dtype=float)[first.mask] / 38.67)
    assert np.allclose(first.values[~first.mask], before.to_numpy(dtype=float)[~first.mask], equal_nan=True)
    none = inject_unit_errors(frame, "chol", 0, "random_row", seed=11)
    assert none.n_changed == 0


def test_whole_site_converts_entire_sites_only():
    frame = pd.DataFrame(
        {
            "chol": np.concatenate([np.full(20, 200.0), np.full(20, 220.0), np.full(10, 0.0)]),
            "site": np.array(["A"] * 20 + ["B"] * 20 + ["C"] * 10),
        }
    )
    injection = inject_unit_errors(frame, "chol", 50, "whole_site", seed=3)
    assert injection.n_changed == 20
    assert abs(injection.realized_fraction - 0.5) < 1e-12
    changed_sites = set(frame.loc[injection.mask, "site"])
    assert len(changed_sites) == 1
    assert "C" not in injection.sites
    untouched = ~injection.mask
    assert np.allclose(injection.values[untouched], frame.loc[untouched, "chol"])


def test_automatic_conversion_changes_only_unambiguous_rows_and_logs_them():
    spec = VARIABLES["chol"]
    original = np.array([200.0, 180.0, 160.0])
    corrupted = original.copy()
    corrupted[0] = original[0] / 38.67
    detection = _result(["auto", "review", "keep"], corrupted, spec)
    fixed, logs = apply_automatic(
        original,
        corrupted,
        detection,
        spec,
        row_id=np.array([10, 11, 12]),
        sites=np.array(["A", "A", "B"]),
        split=np.array(["train", "test", "train"]),
    )
    assert np.isclose(fixed[0], original[0])
    assert np.isclose(fixed[1], corrupted[1])
    assert np.isclose(fixed[2], corrupted[2])
    actions = {row["action"] for row in logs}
    assert actions == {"auto", "review"}
    auto = next(row for row in logs if row["action"] == "auto")
    assert {"old_value", "new_value", "rule", "reason"} <= set(auto)
    assert np.isclose(auto["old_value"], corrupted[0])
    assert np.isclose(auto["new_value"], original[0])
    review = next(row for row in logs if row["action"] == "review")
    assert np.isnan(review["new_value"])


def test_review_decisions_approve_reject_and_convert():
    spec = VARIABLES["weight_kg"]
    original = np.array([70.0, 80.0])
    corrupted = original * spec.factor
    detection = _result(["review", "review"], corrupted, spec)
    fixed, _ = apply_automatic(
        original,
        corrupted,
        detection,
        spec,
        row_id=np.arange(2),
        sites=np.array(["A", "A"]),
        split=np.array(["test", "test"]),
    )
    updated, logs = apply_decisions(
        corrupted,
        fixed,
        detection,
        spec,
        {0: "approve", 1: "reject"},
        np.arange(2),
        np.array(["A", "A"]),
        np.array(["test", "test"]),
        original,
    )
    assert np.isclose(updated[0], original[0])
    assert np.isclose(updated[1], corrupted[1])
    forced, _ = apply_decisions(
        corrupted,
        fixed,
        detection,
        spec,
        {1: "convert"},
        np.arange(2),
        np.array(["A", "A"]),
        np.array(["test", "test"]),
        original,
    )
    assert np.isclose(forced[1], original[1])
    assert {row["action"] for row in logs} >= {"review_approve", "review_reject"}


def test_post_fix_error_counts_residual_and_false_changes():
    original = np.array([10.0, 20.0, 30.0])
    fixed = np.array([10.0, 99.0, 31.0])
    mask = np.array([False, True, False])
    metrics = post_fix_metrics(original, fixed, mask, np.arange(3))
    assert metrics["post_fix_residual_rate"] == 1.0
    assert metrics["post_fix_false_change_rate"] == 0.5


def test_population_second_moment_identity():
    values = np.array([1.0, 2.0, 4.0])
    mean, variance, second, n = population_moments(values)
    assert n == 3
    assert np.isclose(second, np.mean(values**2))
    assert np.isclose(variance, second - mean**2)
