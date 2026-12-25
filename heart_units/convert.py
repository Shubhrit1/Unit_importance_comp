"""Apply a conversion only when the detector calls the scale unambiguous."""

from __future__ import annotations

import numpy as np

from heart_units.constants import VariableSpec
from heart_units.detect import DetectionResult


def post_fix_metrics(
    original: np.ndarray,
    fixed: np.ndarray,
    mask: np.ndarray,
    rows: np.ndarray,
) -> dict[str, float]:
    """Error that remains after conversion, judged against the original measurements."""
    rows = np.asarray(rows, dtype=int)
    if rows.size == 0:
        return {
            "post_fix_mae": np.nan,
            "post_fix_mae_corrupted": np.nan,
            "post_fix_residual_rate": np.nan,
            "post_fix_false_change_rate": np.nan,
        }
    before = np.asarray(original, dtype=float)[rows]
    after = np.asarray(fixed, dtype=float)[rows]
    corrupted = np.asarray(mask, dtype=bool)[rows]
    restored = np.isclose(after, before, rtol=1e-5, atol=1e-4, equal_nan=True)
    abs_err = np.abs(after - before)
    clean = ~corrupted
    return {
        "post_fix_mae": float(np.nanmean(abs_err)),
        "post_fix_mae_corrupted": float(np.nanmean(abs_err[corrupted])) if corrupted.any() else np.nan,
        "post_fix_residual_rate": float(np.mean(~restored[corrupted])) if corrupted.any() else np.nan,
        "post_fix_false_change_rate": float(np.mean(~restored[clean])) if clean.any() else np.nan,
    }


def _log_row(
    index: int,
    row_id: int,
    site: str,
    split: str,
    action: str,
    old_value: float,
    new_value: float | None,
    suggested: float,
    rule: str,
    reason: str,
    original_value: float,
    range_class: str,
) -> dict:
    return {
        "row_index": int(index),
        "row_id": int(row_id),
        "site": site,
        "split": split,
        "action": action,
        "old_value": float(old_value) if np.isfinite(old_value) else np.nan,
        "new_value": np.nan if new_value is None or not np.isfinite(new_value) else float(new_value),
        "suggested_value": float(suggested) if np.isfinite(suggested) else np.nan,
        "rule": rule,
        "reason": reason,
        "original_value": float(original_value) if np.isfinite(original_value) else np.nan,
        "range_class": range_class,
    }


def apply_automatic(
    original: np.ndarray,
    corrupted: np.ndarray,
    detection: DetectionResult,
    spec: VariableSpec,
    row_id: np.ndarray,
    sites: np.ndarray,
    split: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """Convert unambiguous rows. Queue the rest without changing them.

    ``original`` is the ground-truth measurement and is written only into the log.
    """
    original = np.asarray(original, dtype=float)
    corrupted = np.asarray(corrupted, dtype=float)
    fixed = corrupted.copy()
    logs: list[dict] = []
    auto = np.asarray(detection.action == "auto")
    if np.any(auto):
        suggested = np.asarray(detection.suggested_value, dtype=float)
        # Forward conversions suggest value/factor. The inverse-range rule suggests value*factor.
        use_suggested = auto & np.isfinite(suggested)
        fixed[use_suggested] = suggested[use_suggested]
        fallback = auto & ~np.isfinite(suggested)
        if np.any(fallback):
            fixed[fallback] = corrupted[fallback] / spec.factor
    interesting = np.flatnonzero((detection.action == "auto") | (detection.action == "review"))
    for index in interesting:
        action = str(detection.action[index])
        new_value = float(fixed[index]) if action == "auto" else None
        logs.append(
            _log_row(
                int(index),
                int(row_id[index]),
                str(sites[index]),
                str(split[index]),
                action,
                float(corrupted[index]),
                new_value,
                float(detection.suggested_value[index]),
                str(detection.rule[index]),
                str(detection.reason[index]),
                float(original[index]),
                str(detection.range_class[index]),
            )
        )
    return fixed, logs


def apply_decisions(
    corrupted: np.ndarray,
    fixed: np.ndarray,
    detection: DetectionResult,
    spec: VariableSpec,
    decisions: dict[int, str],
    row_id: np.ndarray,
    sites: np.ndarray,
    split: np.ndarray,
    original: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """Apply review decisions keyed by row_id.

    approve converts when the detector suggested a value.
    reject keeps the stored value.
    convert always divides by the pre-specified factor.
    """
    updated = np.array(fixed, dtype=float, copy=True)
    corrupted = np.asarray(corrupted, dtype=float)
    original = np.asarray(original, dtype=float)
    id_to_index = {int(row): index for index, row in enumerate(np.asarray(row_id))}
    logs: list[dict] = []
    for row, decision in decisions.items():
        if decision not in {"approve", "reject", "convert"}:
            continue
        index = id_to_index.get(int(row))
        if index is None or str(detection.action[index]) != "review":
            continue
        suggested = float(detection.suggested_value[index])
        if decision == "convert" or (decision == "approve" and np.isfinite(suggested)):
            updated[index] = corrupted[index] / spec.factor
            action = "review_convert" if decision == "convert" else "review_approve"
        else:
            updated[index] = corrupted[index]
            action = "review_reject" if decision == "reject" else "review_approve"
        logs.append(
            _log_row(
                index,
                int(row),
                str(sites[index]),
                str(split[index]),
                action,
                float(corrupted[index]),
                float(updated[index]),
                suggested,
                str(detection.rule[index]),
                str(detection.reason[index]),
                float(original[index]),
                str(detection.range_class[index]),
            )
        )
    return updated, logs
