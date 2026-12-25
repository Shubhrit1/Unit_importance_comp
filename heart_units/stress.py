"""Train on clean data and apply unit errors to the whole test set.

The scenario definitions follow the root stress_test.py script. Loading, the
stratified splits, preprocessing, seeds, and classifiers are the study's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from heart_units.constants import (
    BP_KPA_PER_MMHG,
    CHOL_MGDL_PER_MMOL,
    FEATURES,
    VARIABLES,
    split_seed,
)
from heart_units.convert import apply_automatic, post_fix_metrics
from heart_units.data import eligible_mask
from heart_units.detect import detect_unit_errors, score_detection
from heart_units.models import evaluate_models, preprocess


@dataclass(frozen=True)
class StressScenario:
    key: str
    label: str
    order: int
    factors: dict[str, float]


# Factors are the study constants. Multiplying by 1/0.133322 is dividing by 0.133322.
STRESS_SCENARIOS: tuple[StressScenario, ...] = (
    StressScenario("clean", "clean", 0, {}),
    StressScenario(
        "new_source",
        "new source in mmol/L and kPa",
        1,
        {"chol": 1.0 / CHOL_MGDL_PER_MMOL, "trestbps": BP_KPA_PER_MMHG},
    ),
    StressScenario(
        "double_chol",
        "cholesterol converted wrongly (x38.67)",
        2,
        {"chol": CHOL_MGDL_PER_MMOL},
    ),
    StressScenario(
        "double_both",
        "cholesterol and blood pressure converted wrongly (x38.67 and /0.133322)",
        3,
        {"chol": CHOL_MGDL_PER_MMOL, "trestbps": 1.0 / BP_KPA_PER_MMHG},
    ),
)

RULE_EXISTING = "existing"
RULE_DOUBLE = "double_conversion"
RULE_NONE = "none"


def scenario_by_key(key: str) -> StressScenario:
    for scenario in STRESS_SCENARIOS:
        if scenario.key == key:
            return scenario
    raise KeyError(key)


def scale_test_columns(state: dict, factors: dict[str, float], test_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Copy every model column and multiply the named test rows by ``factors``.

    Training rows are left as recorded. Missing values stay missing.
    """
    columns = {name: np.array(state["columns"][name], dtype=float, copy=True) for name in FEATURES}
    index = np.asarray(test_idx, dtype=int)
    for name, factor in factors.items():
        columns[name][index] = columns[name][index] * float(factor)
    return columns


def corruption_mask(original: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    """Positive test values. Those are the rows a scenario factor actually changes."""
    mask = np.zeros(len(original), dtype=bool)
    index = np.asarray(test_idx, dtype=int)
    eligible = eligible_mask(original)
    mask[index] = eligible[index]
    return mask


def _score_models(state: dict, test_columns: dict[str, np.ndarray], train_idx: np.ndarray, test_idx: np.ndarray, repeat: int) -> list[dict]:
    train_columns = {name: np.asarray(state["columns"][name], dtype=float)[train_idx] for name in FEATURES}
    held_out = {name: np.asarray(test_columns[name], dtype=float)[test_idx] for name in FEATURES}
    x_train, x_test, names = preprocess(train_columns, held_out)
    return evaluate_models(
        x_train,
        x_test,
        state["y"][train_idx],
        state["y"][test_idx],
        names,
        split_seed(repeat),
        importance=False,
    )


def _repair(state: dict, columns: dict[str, np.ndarray], factors: dict[str, float], train_idx: np.ndarray, test_idx: np.ndarray, repair_double: bool) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    repaired = {name: np.array(values, copy=True) for name, values in columns.items()}
    found = {}
    split = np.full(state["n"], "train", dtype=object)
    split[np.asarray(test_idx, dtype=int)] = "test"
    for name in factors:
        spec = VARIABLES[name]
        detection = detect_unit_errors(
            repaired[name],
            state["sites"],
            train_idx,
            spec,
            repair_double=repair_double,
        )
        fixed, _logs = apply_automatic(
            state["columns"][name],
            repaired[name],
            detection,
            spec,
            state["row_id"],
            state["sites"],
            split,
        )
        repaired[name] = fixed
        found[name] = detection
    return repaired, found


def _detection_row(scenario: StressScenario, rule: str, variable: str, repeat: int, state: dict, detection, fixed: np.ndarray, test_idx: np.ndarray) -> dict:
    original = state["columns"][variable]
    index = np.asarray(test_idx, dtype=int)
    mask = corruption_mask(original, index)
    scored = score_detection(detection.flag, mask, index)
    actions = np.asarray(detection.action)
    rules = np.asarray(detection.rule)
    restored = post_fix_metrics(original, fixed, mask, index)
    return {
        "scenario": scenario.key,
        "scenario_label": scenario.label,
        "scenario_order": scenario.order,
        "rule": rule,
        "variable": variable,
        "repeat": int(repeat),
        "split_seed": split_seed(repeat),
        "precision": scored["precision"],
        "recall": scored["recall"],
        "fpr": scored["fpr"],
        "false_alarms": scored["false_alarms"],
        "n_review": int(np.sum(actions[index] == "review")),
        "n_auto": int(np.sum(actions[index] == "auto")),
        "n_inverse_rule": int(np.sum(rules[index] == "inverse_conversion_range")),
        "n_corrupted": int(np.sum(mask)),
        "n_test": int(index.size),
        "post_fix_residual_rate": restored["post_fix_residual_rate"],
        "post_fix_false_change_rate": restored["post_fix_false_change_rate"],
    }


def _score_rows(scenario: StressScenario, rule: str, stage: str, repeat: int, fitted: list[dict], n_train: int, n_test: int) -> list[dict]:
    rows = []
    for item in fitted:
        rows.append(
            {
                "scenario": scenario.key,
                "scenario_label": scenario.label,
                "scenario_order": scenario.order,
                "rule": rule,
                "stage": stage,
                "repeat": int(repeat),
                "split_seed": split_seed(repeat),
                "model": item["model"],
                "roc_auc": item["roc_auc"],
                "f1": item["f1"],
                "accuracy": item["accuracy"],
                "n_train": int(n_train),
                "n_test": int(n_test),
            }
        )
    return rows


def run_stress(state: dict) -> dict[str, pd.DataFrame]:
    """Score the four scenarios on the splits already stored in ``state``.

    Each corrupted scenario is detected twice: with the existing rules, then
    with the inverse-conversion range rule added. Model scores are stored
    before repair and after each repair. Nothing here refits a threshold.
    """
    detection_rows: list[dict] = []
    score_rows: list[dict] = []
    for repeat in state["repeats"]:
        train_idx, test_idx = state["splits"][int(repeat)]
        n_train = int(len(train_idx))
        n_test = int(len(test_idx))
        for scenario in STRESS_SCENARIOS:
            corrupted = scale_test_columns(state, scenario.factors, test_idx)
            if scenario.key == "clean":
                fitted = _score_models(state, corrupted, train_idx, test_idx, int(repeat))
                score_rows.extend(_score_rows(scenario, RULE_NONE, "clean", int(repeat), fitted, n_train, n_test))
                continue
            before = _score_models(state, corrupted, train_idx, test_idx, int(repeat))
            score_rows.extend(_score_rows(scenario, RULE_NONE, "before_repair", int(repeat), before, n_train, n_test))
            for repair_double, rule in ((False, RULE_EXISTING), (True, RULE_DOUBLE)):
                repaired, found = _repair(state, corrupted, scenario.factors, train_idx, test_idx, repair_double)
                for variable, detection in found.items():
                    detection_rows.append(
                        _detection_row(scenario, rule, variable, int(repeat), state, detection, repaired[variable], test_idx)
                    )
                after = _score_models(state, repaired, train_idx, test_idx, int(repeat))
                score_rows.extend(_score_rows(scenario, rule, "after_repair", int(repeat), after, n_train, n_test))
    return {
        "stress_detection": pd.DataFrame(detection_rows),
        "stress_scores": pd.DataFrame(score_rows),
    }


def _mean_table(frame: pd.DataFrame, group: list[str], values: list[str]) -> pd.DataFrame:
    if frame.empty:
        return frame
    ordered = frame.sort_values([column for column in ("scenario_order", "rule", "variable", "stage", "model") if column in frame.columns])
    grouped = ordered.groupby(group, sort=False)[values]
    return grouped.mean().round(6).reset_index()


def main() -> None:
    """Print stress results. The saved copy is written by the full study."""
    from heart_units.constants import N_REPEATS
    from heart_units.data import load_heart_data
    from heart_units.pipeline import build_state

    loaded = load_heart_data()
    state = build_state(loaded.frame, list(range(N_REPEATS)))
    frames = run_stress(state)
    detection = _mean_table(
        frames["stress_detection"],
        ["scenario_order", "scenario_label", "rule", "variable"],
        ["recall", "false_alarms", "n_review", "post_fix_residual_rate"],
    )
    scores = _mean_table(
        frames["stress_scores"],
        ["scenario_order", "scenario_label", "rule", "stage", "model"],
        ["roc_auc", "f1", "accuracy"],
    )
    print("Detection on the test rows. Existing rule first.")
    print(detection.to_string(index=False))
    print("\nScores. Training rows are clean. Before repair uses the corrupted test set.")
    print(scores.to_string(index=False))
