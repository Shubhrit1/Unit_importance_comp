"""Inject a pre-specified unit conversion into a fraction of rows or whole sites."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from heart_units.constants import VARIABLES, VariableSpec
from heart_units.data import eligible_mask


@dataclass(frozen=True)
class Injection:
    values: np.ndarray
    mask: np.ndarray
    sites: tuple[str, ...]
    n_eligible: int
    n_changed: int
    realized_fraction: float
    factor: float


def _spec(variable: str) -> VariableSpec:
    if variable not in VARIABLES:
        raise KeyError(f"No unit experiment is defined for {variable}.")
    return VARIABLES[variable]


def choose_sites(
    sites: np.ndarray,
    eligible: np.ndarray,
    percent: int,
    seed: int,
) -> tuple[tuple[str, ...], float]:
    """Pick a subset of sites whose eligible share is closest to the requested percent.

    With four cohorts, small percentages often cannot be hit. The closest subset
    is used, and the realized fraction is returned. Ties are broken by the
    smaller subset, then by the corruption seed.
    """
    sites = np.asarray(sites)
    eligible = np.asarray(eligible, dtype=bool)
    counts: dict[str, int] = {}
    for site in sites[eligible]:
        counts[str(site)] = counts.get(str(site), 0) + 1
    names = sorted(counts)
    total = int(sum(counts.values()))
    if total == 0 or percent <= 0 or not names:
        return tuple(), 0.0
    target = total * (percent / 100.0)
    candidates: list[tuple[float, int, tuple[str, ...], int]] = []
    for size in range(len(names) + 1):
        for combo in itertools.combinations(names, size):
            n_changed = sum(counts[name] for name in combo)
            distance = abs(n_changed - target)
            candidates.append((distance, size, combo, n_changed))
    best_distance = min(item[0] for item in candidates)
    tied = [item for item in candidates if item[0] == best_distance]
    smallest = min(item[1] for item in tied)
    tied = [item for item in tied if item[1] == smallest]
    rng = np.random.default_rng(seed)
    pick = tied[int(rng.integers(0, len(tied)))]
    return pick[2], pick[3] / total


def inject_unit_errors(
    frame: pd.DataFrame,
    variable: str,
    percent: int,
    mode: str,
    seed: int,
) -> Injection:
    """Return a corrupted copy of one column and the evaluation mask.

    The mask is for scoring only. Callers must not pass it into detection.
    The input frame is not modified.
    """
    if mode not in {"random_row", "whole_site"}:
        raise ValueError(f"Unknown mode {mode}.")
    spec = _spec(variable)
    original = frame[variable].to_numpy(dtype=float).copy()
    eligible = eligible_mask(original)
    n_eligible = int(eligible.sum())
    mask = np.zeros(len(original), dtype=bool)
    chosen_sites: tuple[str, ...] = tuple()
    if percent < 0 or percent > 100:
        raise ValueError("percent must be between 0 and 100.")
    if n_eligible == 0 or percent == 0:
        realized = 0.0
        n_changed = 0
    elif mode == "random_row":
        eligible_idx = np.flatnonzero(eligible)
        n_changed = int(round(n_eligible * (percent / 100.0)))
        n_changed = min(n_changed, n_eligible)
        if n_changed:
            rng = np.random.default_rng(seed)
            picked = rng.choice(eligible_idx, size=n_changed, replace=False)
            mask[picked] = True
        realized = n_changed / n_eligible
    else:
        chosen_sites, _ = choose_sites(frame["site"].to_numpy(), eligible, percent, seed)
        if chosen_sites:
            mask = eligible & np.isin(frame["site"].to_numpy(), list(chosen_sites))
        n_changed = int(mask.sum())
        realized = (n_changed / n_eligible) if n_eligible else 0.0
    corrupted = original.copy()
    corrupted[mask] = corrupted[mask] * spec.factor
    return Injection(
        values=corrupted,
        mask=mask,
        sites=tuple(chosen_sites),
        n_eligible=n_eligible,
        n_changed=n_changed,
        realized_fraction=float(realized),
        factor=float(spec.factor),
    )
