"""Moments, Welch tests, correlations, and paired score comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from heart_units.constants import METRICS
from heart_units.theory import population_moments, theoretical_moments


def cohens_d(disease: np.ndarray, none: np.ndarray) -> float:
    """Cohen's d for the disease group minus the no-disease group."""
    a = np.asarray(disease, dtype=float)
    b = np.asarray(none, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return np.nan
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled = np.sqrt(((a.size - 1) * var_a + (b.size - 1) * var_b) / (a.size + b.size - 2))
    if not np.isfinite(pooled) or pooled == 0:
        return np.nan
    return float((np.mean(a) - np.mean(b)) / pooled)


def welch_test(disease: np.ndarray, none: np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(disease, dtype=float)
    b = np.asarray(none, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return (np.nan, np.nan, np.nan)
    result = stats.ttest_ind(a, b, equal_var=False)
    return float(result.statistic), float(result.df), float(result.pvalue)


def condition_record(
    values: np.ndarray,
    disease: np.ndarray,
    rows: np.ndarray,
    condition: str,
) -> dict:
    rows = np.asarray(rows, dtype=int)
    observed = np.asarray(values, dtype=float)[rows]
    labels = np.asarray(disease)[rows]
    finite = np.isfinite(observed)
    observed = observed[finite]
    labels = labels[finite]
    mean, variance, second, n = population_moments(observed)
    sample_variance = float(np.var(observed, ddof=1)) if n > 1 else np.nan
    diseased = observed[labels == 1]
    healthy = observed[labels == 0]
    t_stat, df, p_value = welch_test(diseased, healthy)
    return {
        "condition": condition,
        "n": n,
        "mean": mean,
        "population_variance": variance,
        "sample_variance": sample_variance,
        "second_moment": second,
        "welch_t": t_stat,
        "welch_df": df,
        "welch_p": p_value,
        "cohens_d": cohens_d(diseased, healthy),
        "disease_mean": float(np.mean(diseased)) if diseased.size else np.nan,
        "none_mean": float(np.mean(healthy)) if healthy.size else np.nan,
        "n_disease": int(np.sum(labels == 1)),
        "n_none": int(np.sum(labels == 0)),
    }


def pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan, n
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), n


def correlation_records(
    values: np.ndarray,
    others: dict[str, np.ndarray],
    rows: np.ndarray,
    condition: str,
    variable: str,
) -> list[dict]:
    rows = np.asarray(rows, dtype=int)
    current = np.asarray(values, dtype=float)[rows]
    records = []
    for name, column in others.items():
        if name == variable:
            continue
        coefficient, n = pearson(current, np.asarray(column, dtype=float)[rows])
        records.append({"condition": condition, "other": name, "pearson_r": coefficient, "n": n})
    return records


def theory_record(
    original: np.ndarray,
    corrupted: np.ndarray,
    mask: np.ndarray,
    rows: np.ndarray,
    factor: float,
    mode: str,
) -> dict:
    """Compare the random-row moment formula with the corrupted column.

    The algebraic mean of the chosen rows equals the observed mean by construction.
    The formula is that quantity's expectation when the converted rows are a random subset.
    """
    rows = np.asarray(rows, dtype=int)
    before = np.asarray(original, dtype=float)[rows]
    after = np.asarray(corrupted, dtype=float)[rows]
    chosen = np.asarray(mask, dtype=bool)[rows]
    finite = np.isfinite(before) & np.isfinite(after)
    before = before[finite]
    after = after[finite]
    chosen = chosen[finite]
    mean, variance, second, n = population_moments(before)
    p = float(np.mean(chosen)) if n else np.nan
    mean_theory, variance_theory, second_theory = theoretical_moments(mean, second, p, factor)
    mean_obs, variance_obs, second_obs, _ = population_moments(after)
    if n and chosen.any():
        algebraic = float((np.sum(before) + (factor - 1.0) * np.sum(before[chosen])) / n)
    else:
        algebraic = mean
    algebra_gap = float(algebraic - mean_obs) if n else np.nan
    return {
        "formula_applies": int(mode == "random_row"),
        "p": p,
        "c": float(factor),
        "n": n,
        "mean_clean": mean,
        "mean_observed": mean_obs,
        "mean_theory": mean_theory,
        "mean_gap": float(mean_obs - mean_theory) if n else np.nan,
        "second_clean": second,
        "second_observed": second_obs,
        "second_theory": second_theory,
        "second_gap": float(second_obs - second_theory) if n else np.nan,
        "variance_clean": variance,
        "variance_observed": variance_obs,
        "variance_theory": variance_theory,
        "algebra_gap": algebra_gap,
    }


def mean_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float, int]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    n = int(array.size)
    if n == 0:
        return (np.nan, np.nan, np.nan, 0)
    mean = float(np.mean(array))
    if n < 2:
        return (mean, np.nan, np.nan, n)
    se = float(np.std(array, ddof=1) / np.sqrt(n))
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1))
    return mean, mean - critical * se, mean + critical * se, n


def prefer_reviewed(frame: pd.DataFrame) -> pd.DataFrame:
    """Use reviewed rows for a repeat when they exist, otherwise the automatic rows."""
    if frame is None or frame.empty or "source" not in frame.columns:
        return frame
    keys = ["variable", "percent", "mode", "repeat"]
    reviewed = frame.loc[frame["source"] == "reviewed", keys].drop_duplicates()
    if reviewed.empty:
        return frame.loc[frame["source"] == "automatic"].copy()
    marked = frame.merge(reviewed.assign(_reviewed=1), on=keys, how="left")
    keep = ((marked["_reviewed"] == 1) & (marked["source"] == "reviewed")) | (
        marked["_reviewed"].isna() & (marked["source"] == "automatic")
    )
    return frame.iloc[np.flatnonzero(keep.to_numpy())].copy()


def summarise_values(frame: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    if frame is None or frame.empty:
        return pd.DataFrame()
    for key, group in frame.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(group_cols, key))
        for column in value_cols:
            if column not in group.columns:
                continue
            mean, low, high, n = mean_ci(group[column].to_numpy(dtype=float))
            base[f"{column}_mean"] = mean
            base[f"{column}_low"] = low
            base[f"{column}_high"] = high
            base[f"{column}_n"] = n
        rows.append(base)
    return pd.DataFrame(rows)


CONTRASTS = (
    ("corrupted_corrupted", "Corrupted matched minus clean"),
    ("fixed_fixed", "Fixed matched minus clean"),
    ("corrupted_train_clean_test", "Corrupted train / clean test minus clean"),
    ("clean_train_corrupted_test", "Clean train / corrupted test minus clean"),
    ("fixed_train_clean_test", "Fixed train / clean test minus clean"),
    ("clean_train_fixed_test", "Clean train / fixed test minus clean"),
)


def _paired_test(diff: np.ndarray) -> tuple[float, float, float]:
    diff = diff[np.isfinite(diff)]
    if diff.size < 2:
        return (np.nan, np.nan, np.nan)
    spread = float(np.std(diff, ddof=1))
    mean = float(np.mean(diff))
    dz = mean / spread if spread > 0 else np.nan
    if spread == 0:
        p_value = 1.0 if mean == 0 else 0.0
        return (np.nan, p_value, dz)
    result = stats.ttest_rel(diff, np.zeros_like(diff))
    return float(result.statistic), float(result.pvalue), float(dz)


def paired_comparisons(scores: pd.DataFrame) -> pd.DataFrame:
    """Paired differences of each setting against the clean/clean score, by seed."""
    rows: list[dict] = []
    if scores is None or scores.empty:
        return pd.DataFrame()
    group_cols = ["variable", "percent", "mode", "model"]
    for key, group in scores.groupby(group_cols, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        identity = dict(zip(group_cols, key))
        clean = group.loc[group["setting"] == "clean_clean"].drop_duplicates("repeat").set_index("repeat")
        for setting, label in CONTRASTS:
            other = group.loc[group["setting"] == setting].drop_duplicates("repeat").set_index("repeat")
            common = clean.index.intersection(other.index)
            if len(common) == 0:
                continue
            for metric in METRICS:
                base = clean.loc[common, metric].to_numpy(dtype=float)
                alt = other.loc[common, metric].to_numpy(dtype=float)
                diff = alt - base
                mean, low, high, n = mean_ci(diff)
                t_stat, p_value, dz = _paired_test(diff)
                rows.append(
                    {
                        **identity,
                        "contrast": label,
                        "setting": setting,
                        "metric": metric,
                        "n_seeds": n,
                        "mean_clean": float(np.nanmean(base)) if np.isfinite(base).any() else np.nan,
                        "mean_other": float(np.nanmean(alt)) if np.isfinite(alt).any() else np.nan,
                        "mean_diff": mean,
                        "diff_low": low,
                        "diff_high": high,
                        "t_stat": t_stat,
                        "p_value": p_value,
                        "cohens_dz": dz,
                    }
                )
    return pd.DataFrame(rows)
