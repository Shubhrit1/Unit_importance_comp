"""Unit checks that never receive the corruption mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.mixture import GaussianMixture

from heart_units.constants import (
    METADATA_OUTSIDE_ALARM,
    MIXTURE_MIN_TRAIN,
    MIXTURE_SEP_TOLERANCE,
    MIXTURE_STRONG,
    SITE_MIN_TRAIN,
    SITE_RATIO_TOLERANCE,
    VariableSpec,
)
from heart_units.data import eligible_mask


@dataclass(frozen=True)
class Action:
    action: str
    flag: bool
    rule: str
    reason: str


@dataclass
class DetectionResult:
    action: np.ndarray
    flag: np.ndarray
    rule: np.ndarray
    reason: np.ndarray
    range_class: np.ndarray
    suggested_value: np.ndarray
    reference_median: float
    reference_suspect: bool
    site_vote: dict[str, bool]
    site_median: dict[str, float]
    mixture_fitted: bool
    mixture_separation: float | None
    mixture_expected: float | None
    mixture_weight: float | None


def classify_value(value: float, spec: VariableSpec) -> str:
    """Place one measurement on the recorded scale, the alternate scale, both, or neither."""
    if not np.isfinite(value) or value <= 0:
        return "non_positive"
    in_original = spec.original_range[0] <= value <= spec.original_range[1]
    in_alternate = spec.alternate_range[0] <= value <= spec.alternate_range[1]
    if in_original and in_alternate:
        return "both"
    if in_original:
        return "original"
    if in_alternate:
        return "alternate"
    return "neither"


def ranges_overlap(spec: VariableSpec) -> bool:
    low = max(spec.original_range[0], spec.alternate_range[0])
    high = min(spec.original_range[1], spec.alternate_range[1])
    return low <= high


def matches_inverse_conversion(value: float, spec: VariableSpec) -> bool:
    """True when a value looks like the recorded unit divided by the pre-specified factor.

    The value must sit outside both plausible ranges. Multiplying by the pre-specified
    factor must land inside the recorded-unit range. No other threshold is used.
    """
    if not np.isfinite(value) or value <= 0:
        return False
    if classify_value(float(value), spec) != "neither":
        return False
    restored = float(value) * float(spec.factor)
    low, high = spec.original_range
    return bool(low <= restored <= high)


def decide_action(kind: str, site_vote: bool, mixture_vote: bool, reference_suspect: bool) -> Action:
    """Convert only when the recorded and alternate ranges cannot both contain the value."""
    if kind == "non_positive":
        return Action(
            "keep",
            False,
            "not_eligible",
            "Missing or non-positive values are excluded from unit conversion.",
        )
    if kind == "alternate":
        return Action(
            "auto",
            True,
            "range_alternate_only",
            "Value is inside the alternate-unit range and outside the recorded-unit range, so the scale is unambiguous.",
        )
    if kind == "neither":
        return Action(
            "review",
            False,
            "outside_both_ranges",
            "Value is outside both plausible ranges. It is queued and is not treated as a unit conversion.",
        )
    if kind == "original":
        if site_vote and not reference_suspect:
            return Action(
                "review",
                True,
                "site_conflicts_with_value",
                "Value matches the recorded unit, but the training median for its site matches the alternate unit.",
            )
        return Action(
            "keep",
            False,
            "recorded_unit_range",
            "Value sits in the recorded-unit range.",
        )
    if reference_suspect:
        return Action(
            "review",
            True,
            "reference_suspect_overlap",
            "Value is plausible in both units, and the training-data reference median is outside the recorded-unit range.",
        )
    if site_vote or mixture_vote:
        return Action(
            "review",
            True,
            "overlap_needs_review",
            "Value is plausible in both units. Automatic conversion is withheld; site-median or mixture evidence queued it.",
        )
    return Action(
        "keep",
        False,
        "overlap_no_evidence",
        "Value is plausible in both units and neither the site median nor the mixture marked it. Automatic conversion is withheld.",
    )


def metadata_check(values: np.ndarray, declared_unit: str | None, spec: VariableSpec) -> dict:
    """Column-level label check: correct, missing, or wrong, plus a range check.

    ``label_status`` compares the declared unit with the recorded unit and does
    not look at the numbers. A second check asks whether positive values sit
    inside the declared unit's plausible range. The corruption mask is not an input.
    """
    array = np.asarray(values, dtype=float)
    usable = array[eligible_mask(array)]
    range_map = {
        spec.original_unit: spec.original_range,
        spec.alternate_unit: spec.alternate_range,
    }
    fractions: dict[str, float] = {}
    for unit, bounds in range_map.items():
        if len(usable) == 0:
            fractions[unit] = np.nan
        else:
            inside = (usable >= bounds[0]) & (usable <= bounds[1])
            fractions[unit] = float(np.mean(inside))

    if declared_unit is None or str(declared_unit).strip() == "":
        label_status = "missing"
        declared = ""
    else:
        declared = str(declared_unit).strip()
        label_status = "correct" if declared == spec.original_unit else "wrong"

    if declared not in range_map or len(usable) == 0:
        inside = np.nan
        outside = np.nan
        value_conflict = False
        if len(usable) == 0:
            value_reason = "There are no positive values to compare with a unit range."
        else:
            value_reason = "The declared unit has no range in this study, so values were not scored against it."
    else:
        inside = fractions[declared]
        outside = 1.0 - inside
        value_conflict = bool(outside > METADATA_OUTSIDE_ALARM)
        if value_conflict:
            value_reason = (
                f"{outside:.1%} of positive values fall outside the plausible range "
                f"for the declared unit {declared}."
            )
        else:
            value_reason = (
                f"At least {1.0 - METADATA_OUTSIDE_ALARM:.0%} of positive values sit "
                f"inside the declared {declared} range."
            )

    if len(usable) == 0 and label_status == "correct":
        status = "missing"
        alarm = True
        reason = "The label matches the recorded unit, but there are no positive values to check. " + value_reason
    elif label_status == "missing":
        status = "missing"
        alarm = True
        reason = "No unit label is recorded for this column. " + value_reason
    elif label_status == "wrong":
        status = "wrong"
        alarm = True
        reason = (
            f"Declared unit '{declared}' does not match the recorded unit {spec.original_unit}. " + value_reason
        )
    elif value_conflict:
        status = "wrong"
        alarm = True
        reason = f"The label {declared} matches the recorded unit, but the values do not. " + value_reason
    else:
        status = "ok"
        alarm = False
        reason = f"The label matches {spec.original_unit}. " + value_reason

    return {
        "label_status": label_status,
        "status": status,
        "alarm": alarm,
        "declared_unit": declared,
        "fraction_inside_declared": inside,
        "fraction_outside_declared": outside,
        "fraction_inside_original": fractions[spec.original_unit],
        "fraction_inside_alternate": fractions[spec.alternate_unit],
        "n_positive": int(len(usable)),
        "value_conflict": bool(value_conflict),
        "reason": reason,
    }


def matches_factor(ratio: float, factor: float, tolerance: float = SITE_RATIO_TOLERANCE) -> bool:
    if not np.isfinite(ratio) or ratio <= 0 or not np.isfinite(factor) or factor <= 0:
        return False
    return abs(ratio - factor) / abs(factor) <= tolerance


def closer_to_alternate(value: float, reference: float, factor: float) -> bool:
    if not np.isfinite(value) or value <= 0 or not np.isfinite(reference) or reference <= 0:
        return False
    if not np.isfinite(factor) or factor <= 0:
        return False
    log_gap = np.log(value / reference)
    return abs(log_gap - np.log(factor)) < abs(log_gap)


def _fit_mixture(train_values: np.ndarray, spec: VariableSpec) -> tuple[GaussianMixture, int, float, float, float] | None:
    usable = train_values[eligible_mask(train_values)]
    if usable.size < MIXTURE_MIN_TRAIN:
        return None
    logged = np.log(usable)
    if float(np.std(logged)) < 1e-6:
        return None
    model = GaussianMixture(
        n_components=2,
        covariance_type="full",
        random_state=0,
        n_init=3,
        reg_covar=1e-5,
    )
    try:
        model.fit(logged.reshape(-1, 1))
    except ValueError:
        return None
    means = model.means_.ravel()
    order = np.argsort(means)
    separation = float(means[order[1]] - means[order[0]])
    expected = float(abs(np.log(spec.factor)))
    if expected <= 0 or abs(separation - expected) / expected > MIXTURE_SEP_TOLERANCE:
        return None
    converted_index = int(order[0] if spec.factor < 1 else order[1])
    center = float(np.exp(means[converted_index]))
    low, high = spec.alternate_range
    if not (low <= center <= high):
        return None
    weight = float(model.weights_.ravel()[converted_index])
    if weight < 0.01:
        return None
    return model, converted_index, separation, expected, weight


def detect_unit_errors(
    values: np.ndarray,
    sites: np.ndarray,
    train_idx: np.ndarray,
    spec: VariableSpec,
    repair_double: bool = False,
) -> DetectionResult:
    """Detect alternate-unit values from ranges, training medians, and a log mixture.

    Parameters are the column, the site labels, the training-row positions, and
    the pre-specified unit pair. There is no argument for which rows were corrupted.

    ``repair_double`` adds one range rule. A value outside both plausible ranges
    is treated as an inverse conversion when multiplying by the pre-specified
    factor lands inside the recorded-unit range. The fraction-injection study
    leaves this off.
    """
    values = np.asarray(values, dtype=float)
    sites = np.asarray(sites)
    train_idx = np.asarray(train_idx, dtype=int)
    n = len(values)
    train_values = values[train_idx]
    train_eligible = train_values[eligible_mask(train_values)]
    if train_eligible.size:
        reference = float(np.median(train_eligible))
    else:
        reference = float("nan")
    reference_suspect = not (
        np.isfinite(reference) and spec.original_range[0] <= reference <= spec.original_range[1]
    )

    site_vote: dict[str, bool] = {}
    site_median: dict[str, float] = {}
    train_sites = sites[train_idx]
    for site in pd_unique(sites):
        member = train_sites == site
        site_values = train_values[member]
        site_values = site_values[eligible_mask(site_values)]
        if site_values.size == 0:
            site_median[site] = float("nan")
            site_vote[site] = False
            continue
        median = float(np.median(site_values))
        site_median[site] = median
        ratio = median / reference if np.isfinite(reference) and reference > 0 else float("nan")
        site_vote[site] = (
            site_values.size >= SITE_MIN_TRAIN
            and (not reference_suspect)
            and matches_factor(ratio, spec.factor)
        )

    mixture = None if reference_suspect else _fit_mixture(train_values, spec)
    responsibility = np.full(n, np.nan)
    mixture_fitted = mixture is not None
    mixture_separation = None
    mixture_expected = None
    mixture_weight = None
    if mixture is not None:
        model, converted_index, mixture_separation, mixture_expected, mixture_weight = mixture
        usable = eligible_mask(values)
        if usable.any():
            proba = model.predict_proba(np.log(values[usable]).reshape(-1, 1))
            responsibility[usable] = proba[:, converted_index]

    actions = np.empty(n, dtype=object)
    flags = np.zeros(n, dtype=bool)
    rules = np.empty(n, dtype=object)
    reasons = np.empty(n, dtype=object)
    classes = np.empty(n, dtype=object)
    suggested = np.full(n, np.nan)
    for i in range(n):
        raw = float(values[i]) if np.isfinite(values[i]) else np.nan
        kind = classify_value(raw, spec)
        classes[i] = kind
        site = str(sites[i])
        resp = responsibility[i]
        mixture_vote = bool(
            mixture_fitted
            and np.isfinite(resp)
            and resp >= MIXTURE_STRONG
            and closer_to_alternate(raw, reference, spec.factor)
            and not reference_suspect
        )
        if repair_double and matches_inverse_conversion(raw, spec):
            decision = Action(
                "auto",
                True,
                "inverse_conversion_range",
                "Value is outside both plausible ranges, and multiplying by the pre-specified factor lands inside the recorded-unit range. That matches an inverse conversion of a recorded-unit value.",
            )
            suggested[i] = raw * float(spec.factor)
        else:
            decision = decide_action(kind, bool(site_vote.get(site, False)), mixture_vote, reference_suspect)
            if decision.action == "auto" or (decision.action == "review" and kind == "both"):
                suggested[i] = raw / float(spec.factor)
        actions[i] = decision.action
        flags[i] = decision.flag
        rules[i] = decision.rule
        reasons[i] = decision.reason
    return DetectionResult(
        action=actions,
        flag=flags,
        rule=rules,
        reason=reasons,
        range_class=classes,
        suggested_value=suggested,
        reference_median=reference,
        reference_suspect=bool(reference_suspect),
        site_vote=site_vote,
        site_median=site_median,
        mixture_fitted=mixture_fitted,
        mixture_separation=mixture_separation,
        mixture_expected=mixture_expected,
        mixture_weight=mixture_weight,
    )


def pd_unique(sites: np.ndarray) -> list[str]:
    seen: list[str] = []
    for site in sites:
        label = str(site)
        if label not in seen:
            seen.append(label)
    return seen


def classification_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Precision, recall, and false-alarm rate. Empty denominators stay missing."""
    truth = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(truth & pred))
    fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred))
    tn = int(np.sum(~truth & ~pred))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
        "recall": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else np.nan,
        "false_alarms": fp,
        "n_rows": int(truth.size),
        "n_positive": int(np.sum(truth)),
    }


def score_detection(flag: np.ndarray, mask: np.ndarray, rows: np.ndarray) -> dict[str, float]:
    """Score flags on ``rows`` only. The mask is an evaluation label, not a detector input."""
    rows = np.asarray(rows, dtype=int)
    return classification_counts(np.asarray(mask, dtype=bool)[rows], np.asarray(flag, dtype=bool)[rows])
