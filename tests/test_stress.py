"""Stress scenarios, the inverse-conversion range rule, and repair."""

from __future__ import annotations

import inspect

import numpy as np

from heart_units.constants import BP_KPA_PER_MMHG, CHOL_MGDL_PER_MMOL, VARIABLES
from heart_units.convert import apply_automatic
from heart_units.corrupt import inject_unit_errors
from heart_units.data import load_heart_data
from heart_units.detect import detect_unit_errors, matches_inverse_conversion
from heart_units.pipeline import build_state
from heart_units.stress import STRESS_SCENARIOS, scale_test_columns, scenario_by_key, run_stress


def test_double_rule_is_off_unless_requested():
    default = inspect.signature(detect_unit_errors).parameters["repair_double"].default
    assert default is False
    assert "mask" not in inspect.signature(detect_unit_errors).parameters


def test_scenario_factors_match_the_stated_conversions():
    assert scenario_by_key("clean").factors == {}
    new_source = scenario_by_key("new_source").factors
    assert new_source["chol"] == 1.0 / CHOL_MGDL_PER_MMOL
    assert new_source["trestbps"] == BP_KPA_PER_MMHG
    assert scenario_by_key("double_chol").factors == {"chol": CHOL_MGDL_PER_MMOL}
    both = scenario_by_key("double_both").factors
    assert both["chol"] == CHOL_MGDL_PER_MMOL
    assert both["trestbps"] == 1.0 / BP_KPA_PER_MMHG
    assert [item.key for item in STRESS_SCENARIOS] == ["clean", "new_source", "double_chol", "double_both"]


def test_existing_detector_queues_double_conversion_and_the_range_rule_repairs_it():
    spec = VARIABLES["chol"]
    original = np.array([186.0, 220.0, 250.0, 198.0])
    doubled = original * CHOL_MGDL_PER_MMOL
    sites = np.array(["A"] * len(original))
    train = np.arange(len(original))
    without = detect_unit_errors(doubled, sites, train, spec, repair_double=False)
    assert np.all(without.range_class == "neither")
    assert np.all(without.action == "review")
    assert not np.any(without.flag)
    assert np.all(~np.isfinite(without.suggested_value))
    fixed_without, logs_without = apply_automatic(
        original, doubled, without, spec, np.arange(len(original)), sites, np.array(["test"] * len(original))
    )
    assert np.allclose(fixed_without, doubled)
    assert {row["action"] for row in logs_without} == {"review"}

    with_rule = detect_unit_errors(doubled, sites, train, spec, repair_double=True)
    assert np.all(with_rule.action == "auto")
    assert np.all(with_rule.flag)
    assert np.all(with_rule.rule == "inverse_conversion_range")
    assert np.allclose(with_rule.suggested_value, original)
    fixed, logs = apply_automatic(
        original, doubled, with_rule, spec, np.arange(len(original)), sites, np.array(["test"] * len(original))
    )
    assert np.allclose(fixed, original)
    assert np.allclose([row["new_value"] for row in logs], original)

    pressure = VARIABLES["trestbps"]
    bp = np.array([120.0, 140.0, 100.0, 128.0])
    bp_doubled = bp / BP_KPA_PER_MMHG
    assert all(matches_inverse_conversion(value, pressure) for value in bp_doubled)
    bp_detected = detect_unit_errors(bp_doubled, sites, train, pressure, repair_double=True)
    bp_fixed, _ = apply_automatic(
        bp, bp_doubled, bp_detected, pressure, np.arange(len(bp)), sites, np.array(["test"] * len(bp))
    )
    assert np.allclose(bp_fixed, bp)

    # Outside both ranges, but not brought back into the recorded range by the factor.
    outlier = np.array([5000.0, 120.0, 130.0, 110.0])
    assert matches_inverse_conversion(5000.0, pressure) is False
    outlier_detected = detect_unit_errors(outlier, sites, train, pressure, repair_double=True)
    assert outlier_detected.action[0] == "review"
    assert outlier_detected.flag[0] == False
    gap = np.array([30.0, 220.0, 210.0, 200.0])
    assert matches_inverse_conversion(30.0, spec) is False
    gap_detected = detect_unit_errors(gap, sites, train, spec, repair_double=True)
    assert gap_detected.action[0] == "review"
    assert gap_detected.rule[0] == "outside_both_ranges"


def test_double_rule_does_not_change_a_forward_conversion():
    clean = np.full(80, 210.0)
    values = clean.copy()
    values[:20] = 210.0 / CHOL_MGDL_PER_MMOL
    sites = np.array(["A"] * len(values))
    train = np.arange(len(values))
    spec = VARIABLES["chol"]
    without = detect_unit_errors(values, sites, train, spec, repair_double=False)
    with_rule = detect_unit_errors(values, sites, train, spec, repair_double=True)
    assert np.array_equal(without.action, with_rule.action)
    assert np.array_equal(without.flag, with_rule.flag)
    assert np.allclose(without.suggested_value, with_rule.suggested_value, equal_nan=True)
    assert np.all(without.action[:20] == "auto")
    assert np.allclose(without.suggested_value[:20], clean[:20])

    loaded = load_heart_data()
    injection = inject_unit_errors(loaded.frame, "chol", 25, "random_row", seed=4)
    train_idx = np.arange(0, len(loaded.frame), 2)
    plain = detect_unit_errors(injection.values, loaded.frame["site"].to_numpy(), train_idx, spec)
    extra = detect_unit_errors(injection.values, loaded.frame["site"].to_numpy(), train_idx, spec, repair_double=True)
    assert np.array_equal(plain.action, extra.action)
    assert np.allclose(plain.suggested_value, extra.suggested_value, equal_nan=True)


def test_stress_run_keeps_training_rows_and_repairs_only_with_the_new_rule():
    loaded = load_heart_data()
    state = build_state(loaded.frame, [0])
    train_idx, test_idx = state["splits"][0]
    doubled = scale_test_columns(state, scenario_by_key("double_both").factors, test_idx)
    assert np.allclose(doubled["chol"][train_idx], state["columns"]["chol"][train_idx], equal_nan=True)
    assert np.allclose(doubled["trestbps"][train_idx], state["columns"]["trestbps"][train_idx], equal_nan=True)
    assert np.allclose(
        doubled["chol"][test_idx],
        state["columns"]["chol"][test_idx] * CHOL_MGDL_PER_MMOL,
        equal_nan=True,
    )
    assert np.allclose(
        doubled["trestbps"][test_idx],
        state["columns"]["trestbps"][test_idx] / BP_KPA_PER_MMHG,
        equal_nan=True,
    )
    new_source = scale_test_columns(state, scenario_by_key("new_source").factors, test_idx)
    assert np.allclose(
        new_source["chol"][test_idx],
        state["columns"]["chol"][test_idx] / CHOL_MGDL_PER_MMOL,
        equal_nan=True,
    )
    assert np.allclose(
        new_source["trestbps"][test_idx],
        state["columns"]["trestbps"][test_idx] * BP_KPA_PER_MMHG,
        equal_nan=True,
    )

    frames = run_stress(state)
    detection = frames["stress_detection"]
    scores = frames["stress_scores"]
    assert set(scores["scenario"]) == {"clean", "new_source", "double_chol", "double_both"}
    assert set(scores["model"]) == {"majority", "logistic_regression", "knn", "random_forest"}
    existing = detection[(detection["scenario"] == "double_both") & (detection["rule"] == "existing")]
    repaired = detection[(detection["scenario"] == "double_both") & (detection["rule"] == "double_conversion")]
    assert len(existing) == 2
    assert (existing["recall"] == 0).all()
    assert (existing["n_review"] > 0).all()
    assert (existing["post_fix_residual_rate"] == 1).all()
    assert (repaired["recall"] == 1).all()
    assert (repaired["n_inverse_rule"] == repaired["n_corrupted"]).all()
    assert (repaired["post_fix_residual_rate"] == 0).all()
    assert (repaired["false_alarms"] == 0).all()
    before = scores[(scores["scenario"] == "double_chol") & (scores["stage"] == "before_repair")]
    after_existing = scores[
        (scores["scenario"] == "double_chol") & (scores["stage"] == "after_repair") & (scores["rule"] == "existing")
    ]
    after_rule = scores[
        (scores["scenario"] == "double_chol")
        & (scores["stage"] == "after_repair")
        & (scores["rule"] == "double_conversion")
    ]
    assert len(before) == 4 and len(after_existing) == 4 and len(after_rule) == 4
    clean = scores[scores["scenario"] == "clean"][["model", "roc_auc", "accuracy"]].reset_index(drop=True)
    restored_scores = after_rule[["model", "roc_auc", "accuracy"]].reset_index(drop=True)
    assert clean["model"].tolist() == restored_scores["model"].tolist()
    assert np.allclose(clean["roc_auc"], restored_scores["roc_auc"])
    assert np.allclose(clean["accuracy"], restored_scores["accuracy"])
