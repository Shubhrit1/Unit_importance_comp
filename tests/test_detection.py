"""Tests for unit detection. The detector never receives the corruption mask."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from heart_units.constants import VARIABLES
from heart_units.data import load_heart_data
from heart_units.detect import (
    classify_value,
    decide_action,
    detect_unit_errors,
    metadata_check,
    ranges_overlap,
    score_detection,
)
from heart_units.corrupt import inject_unit_errors
from heart_units.models import preprocess


def test_detector_signature_has_no_corruption_mask():
    parameters = inspect.signature(detect_unit_errors).parameters
    assert "mask" not in parameters
    assert "corrupted_mask" not in parameters


def test_metadata_correct_missing_and_wrong_labels():
    spec = VARIABLES["chol"]
    clean = np.full(80, 220.0)
    correct = metadata_check(clean, "mg/dL", spec)
    missing = metadata_check(clean, None, spec)
    blank = metadata_check(clean, "  ", spec)
    wrong = metadata_check(clean, "mmol/L", spec)
    unknown = metadata_check(clean, "bushels", spec)
    conflict = metadata_check(clean / 38.67, "mg/dL", spec)
    assert correct["label_status"] == "correct" and correct["status"] == "ok" and correct["alarm"] is False
    assert missing["label_status"] == "missing" and missing["status"] == "missing" and missing["alarm"] is True
    assert blank["label_status"] == "missing"
    assert wrong["label_status"] == "wrong" and wrong["status"] == "wrong"
    assert unknown["label_status"] == "wrong"
    assert conflict["label_status"] == "correct"
    assert conflict["value_conflict"] is True and conflict["status"] == "wrong"


def test_ranges_and_actions():
    chol = VARIABLES["chol"]
    weight = VARIABLES["weight_kg"]
    assert ranges_overlap(chol) is False
    assert ranges_overlap(weight) is True
    assert classify_value(220.0, chol) == "original"
    assert classify_value(5.2, chol) == "alternate"
    assert classify_value(100.0, weight) == "both"
    assert classify_value(250.0, weight) == "alternate"
    assert classify_value(60.0, weight) == "original"
    assert classify_value(np.nan, chol) == "non_positive"
    assert decide_action("alternate", False, False, False).action == "auto"
    overlap = decide_action("both", True, True, False)
    assert overlap.action == "review" and overlap.flag is True
    assert decide_action("both", False, False, False).action == "keep"
    outside = decide_action("neither", False, False, False)
    assert outside.action == "review" and outside.flag is False


def test_range_detector_finds_mmol_without_the_mask():
    rng = np.random.default_rng(0)
    clean = rng.uniform(140, 320, 240)
    values = clean.copy()
    values[:30] = clean[:30] / 38.67
    mask = np.zeros(len(values), dtype=bool)
    mask[:30] = True
    result = detect_unit_errors(values, np.array(["A"] * len(values)), np.arange(len(values)), VARIABLES["chol"])
    assert np.all(result.action[:30] == "auto")
    assert np.all(result.action[30:] == "keep")
    scored = score_detection(result.flag, mask, np.arange(len(values)))
    assert scored["precision"] == 1
    assert scored["recall"] == 1
    assert scored["false_alarms"] == 0


def test_site_ratio_flags_a_converted_site_and_a_bad_reference():
    clean = np.full(240, 230.0)
    values = clean.copy()
    sites = np.array(["A"] * 200 + ["B"] * 40)
    values[200:] = 230.0 / 38.67
    result = detect_unit_errors(values, sites, np.arange(len(values)), VARIABLES["chol"])
    assert result.reference_suspect is False
    assert result.site_vote["B"] is True
    assert result.site_vote["A"] is False
    all_converted = clean / 38.67
    suspect = detect_unit_errors(all_converted, sites, np.arange(len(values)), VARIABLES["chol"])
    assert suspect.reference_suspect is True
    assert suspect.mixture_fitted is False
    assert suspect.site_vote["A"] is False
    assert np.all(suspect.action == "auto")


def test_weight_overlap_is_not_auto_converted():
    values = np.concatenate([np.full(30, 95.0), np.array([250.0, 60.0])])
    sites = np.array(["A"] * len(values))
    result = detect_unit_errors(values, sites, np.arange(len(values)), VARIABLES["weight_kg"])
    assert np.all(result.action[:30] == "keep")
    assert result.range_class[0] == "both"
    assert result.action[-2] == "auto"
    assert result.action[-1] == "keep"


def test_empty_cholesterol_column_does_not_crash():
    values = np.full(12, np.nan)
    sites = np.array(["Switzerland"] * 12)
    result = detect_unit_errors(values, sites, np.arange(8), VARIABLES["chol"])
    assert np.all(result.action == "keep")
    loaded = load_heart_data()
    injection = inject_unit_errors(loaded.frame, "chol", 50, "whole_site", seed=5)
    assert "Switzerland" not in injection.sites
    detect_unit_errors(
        injection.values,
        loaded.frame["site"].to_numpy(),
        np.arange(0, len(loaded.frame), 2),
        VARIABLES["chol"],
    )


def test_imputer_uses_training_rows_only():
    train = {name: np.zeros(4, dtype=float) for name in (
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "weight_kg"
    )}
    test = {name: np.zeros(3, dtype=float) for name in train}
    train["chol"] = np.array([100.0, np.nan, 200.0, 300.0])
    test["chol"] = np.array([np.nan, 999.0, np.nan])
    train["cp"] = np.array([1, 1, 2, 4], dtype=float)
    test["cp"] = np.array([np.nan, 3, 4], dtype=float)
    train["restecg"] = np.array([0, 1, 0, 2], dtype=float)
    test["restecg"] = np.array([2, np.nan, 1], dtype=float)
    x_train, x_test, names = preprocess(train, test)
    chol = names.index("chol")
    assert np.isclose(x_train[1, chol], 200.0)
    assert np.isclose(x_test[0, chol], 200.0)
    assert np.isclose(x_test[1, chol], 999.0)
    assert "cp_1" not in names and "cp_4" in names
    assert "restecg_0" not in names and "restecg_2" in names
