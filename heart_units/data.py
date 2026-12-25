"""Load the four processed UCI Heart Disease cohorts and audit them."""

from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from heart_units.constants import (
    CONTINUOUS_COLUMNS,
    FEATURES,
    RAW_COLUMNS,
    SITE_FILES,
    SITE_URLS,
    WEIGHT_SEED,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

LEVEL = {
    "age": "continuous",
    "sex": "binary",
    "cp": "categorical",
    "trestbps": "continuous",
    "chol": "continuous",
    "fbs": "binary",
    "restecg": "categorical",
    "thalach": "continuous",
    "exang": "binary",
    "oldpeak": "continuous",
    "slope": "categorical",
    "ca": "categorical",
    "thal": "categorical",
    "num": "ordinal",
    "disease": "binary",
    "weight_kg": "continuous",
    "site": "categorical",
}


class DataLoadError(RuntimeError):
    """Raised when the four cohort files cannot be read or downloaded."""


@dataclass
class LoadedData:
    frame: pd.DataFrame
    audit: pd.DataFrame
    missingness: pd.DataFrame
    site_summary: pd.DataFrame
    category_counts: pd.DataFrame
    source: str
    file_sha256: dict[str, str]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "heart-unit-study/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            dest.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DataLoadError(f"Could not download {url}: {exc}") from exc


def ensure_raw_files(data_dir: Path | None = None) -> dict[str, Path]:
    """Return local paths, downloading any cohort file that is not already present."""
    folder = Path(data_dir) if data_dir else DATA_DIR
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for site, filename in SITE_FILES.items():
        path = folder / filename
        if not path.exists() or path.stat().st_size == 0:
            _download_file(SITE_URLS[site], path)
        paths[site] = path
    return paths


def _read_processed(path: Path) -> tuple[pd.DataFrame, pd.Series, int]:
    text = pd.read_csv(path, header=None, names=RAW_COLUMNS, dtype=str, keep_default_na=False)
    if text.shape[1] != len(RAW_COLUMNS):
        raise DataLoadError(f"{path.name} has {text.shape[1]} columns; expected {len(RAW_COLUMNS)}.")
    question_marks = text.apply(lambda col: col.str.strip().eq("?").sum())
    chol_zeros = int(text["chol"].str.strip().isin(["0", "0.0"]).sum())
    numeric = text.replace(r"^\s*\?\s*$", np.nan, regex=True)
    for column in RAW_COLUMNS:
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    return numeric, question_marks, chol_zeros


def _site_from_filename(name: str) -> str | None:
    lowered = name.lower()
    if "cleveland" in lowered:
        return "Cleveland"
    if "hungar" in lowered:
        return "Hungarian"
    if "switz" in lowered:
        return "Switzerland"
    if "long-beach" in lowered or "long_beach" in lowered or lowered.endswith("va.data") or ".va." in lowered:
        return "VA"
    return None


def files_from_uploads(uploads: list) -> dict[str, Path]:
    """Persist manually supplied files and map them onto the four sites."""
    folder = DATA_DIR / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    for upload in uploads:
        site = _site_from_filename(getattr(upload, "name", ""))
        if site is None:
            raise DataLoadError(
                f"Could not tell which cohort '{getattr(upload, 'name', 'upload')}' is. "
                "Name the file so it contains cleveland, hungarian, switzerland, or va."
            )
        path = folder / SITE_FILES[site]
        path.write_bytes(upload.getvalue())
        found[site] = path
    missing = [site for site in SITE_FILES if site not in found]
    if missing:
        raise DataLoadError("Still missing cohort files: " + ", ".join(missing) + ".")
    return found


def add_synthetic_weight(frame: pd.DataFrame, seed: int = WEIGHT_SEED) -> pd.DataFrame:
    """Add a clearly synthetic kilogram column. It is not part of the UCI files."""
    out = frame.copy()
    rng = np.random.default_rng(seed)
    age = out["age"].to_numpy(dtype=float)
    sex = out["sex"].to_numpy(dtype=float)
    sex = np.where(np.isfinite(sex), sex, 1.0)
    base = np.where(sex == 1.0, 82.0, 68.0)
    weight = base + 0.15 * (age - 50.0) + rng.normal(0.0, 11.0, size=len(out))
    out["weight_kg"] = np.round(np.clip(weight, 48.0, 125.0), 2)
    return out


def _build_frame(site_frames: list[pd.DataFrame]) -> pd.DataFrame:
    frame = pd.concat(site_frames, ignore_index=True)
    # The assignment treats cholesterol recorded as 0 as missing. "?" is already NaN.
    frame["chol"] = frame["chol"].mask(frame["chol"] == 0)
    frame["disease"] = np.where(frame["num"].isna(), np.nan, (frame["num"] > 0).astype(float))
    frame = add_synthetic_weight(frame)
    frame.insert(0, "row_id", np.arange(len(frame), dtype=int))
    if frame["disease"].isna().any():
        raise DataLoadError("Target num is missing for at least one row.")
    frame["disease"] = frame["disease"].astype(int)
    frame.attrs["units"] = {
        "age": "years",
        "trestbps": "mmHg",
        "chol": "mg/dL",
        "thalach": "beats per minute",
        "oldpeak": "mm ST depression",
        "weight_kg": "kg",
    }
    frame.attrs["weight_kg_is_synthetic"] = True
    return frame


def load_from_paths(paths: dict[str, Path], source: str) -> LoadedData:
    site_frames: list[pd.DataFrame] = []
    qmark_rows: list[dict] = []
    zero_rows: list[dict] = []
    hashes: dict[str, str] = {}
    for site in SITE_FILES:
        path = paths[site]
        numeric, question_marks, chol_zeros = _read_processed(path)
        numeric.insert(0, "site", site)
        site_frames.append(numeric)
        hashes[site] = _sha256(path)
        for column, count in question_marks.items():
            qmark_rows.append({"site": site, "variable": column, "n_question_mark": int(count)})
        zero_rows.append({"site": site, "n_chol_zero": chol_zeros, "n_rows": int(len(numeric))})
    frame = _build_frame(site_frames)
    qmarks = pd.DataFrame(qmark_rows)
    zeros = pd.DataFrame(zero_rows)
    return LoadedData(
        frame=frame,
        audit=audit_frame(frame, qmarks, zeros),
        missingness=missingness_table(frame, qmarks, zeros),
        site_summary=site_summary(frame),
        category_counts=category_counts(frame),
        source=source,
        file_sha256=hashes,
    )


def load_heart_data(data_dir: Path | None = None) -> LoadedData:
    paths = ensure_raw_files(data_dir)
    return load_from_paths(paths, source="local" if data_dir is None else "download_or_local")


def load_uploads(uploads: list) -> LoadedData:
    paths = files_from_uploads(uploads)
    return load_from_paths(paths, source="upload")


def _empty_stat() -> dict:
    return {
        "n": 0,
        "n_missing": 0,
        "n_nonpositive": 0,
        "mean": np.nan,
        "std": np.nan,
        "min": np.nan,
        "q1": np.nan,
        "median": np.nan,
        "q3": np.nan,
        "max": np.nan,
    }


def _numeric_stats(values: pd.Series) -> dict:
    observed = values.to_numpy(dtype=float)
    missing = int(np.isnan(observed).sum())
    finite = observed[np.isfinite(observed)]
    nonpositive = int((finite <= 0).sum()) if len(finite) else 0
    if len(finite) == 0:
        stats = _empty_stat()
        stats["n"] = int(len(values))
        stats["n_missing"] = missing
        return stats
    quartiles = np.quantile(finite, [0.25, 0.5, 0.75])
    return {
        "n": int(len(values)),
        "n_missing": missing,
        "n_nonpositive": nonpositive,
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan,
        "min": float(np.min(finite)),
        "q1": float(quartiles[0]),
        "median": float(quartiles[1]),
        "q3": float(quartiles[2]),
        "max": float(np.max(finite)),
    }


def site_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    columns = [column for column in list(RAW_COLUMNS) + ["disease", "weight_kg"] if column in frame.columns]
    for site, group in frame.groupby("site", sort=False):
        for column in columns:
            stats = _numeric_stats(group[column])
            stats.update({"site": site, "variable": column, "level": LEVEL.get(column, "other")})
            rows.append(stats)
    overall = frame
    for column in columns:
        stats = _numeric_stats(overall[column])
        stats.update({"site": "All sites", "variable": column, "level": LEVEL.get(column, "other")})
        rows.append(stats)
    ordered = ["site", "variable", "level", "n", "n_missing", "n_nonpositive", "mean", "std", "min", "q1", "median", "q3", "max"]
    return pd.DataFrame(rows)[ordered]


def missingness_table(frame: pd.DataFrame, qmarks: pd.DataFrame, zeros: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    columns = [column for column in RAW_COLUMNS if column in frame.columns]
    zero_map = zeros.set_index("site")["n_chol_zero"].to_dict()
    for site, group in frame.groupby("site", sort=False):
        site_q = qmarks.loc[qmarks["site"] == site].set_index("variable")["n_question_mark"]
        for column in columns:
            n_missing = int(group[column].isna().sum())
            rows.append(
                {
                    "site": site,
                    "variable": column,
                    "n_rows": int(len(group)),
                    "n_missing": n_missing,
                    "pct_missing": 100.0 * n_missing / len(group) if len(group) else np.nan,
                    "n_question_mark_in_file": int(site_q.get(column, 0)),
                    "n_chol_zero_set_to_missing": int(zero_map.get(site, 0)) if column == "chol" else 0,
                }
            )
    return pd.DataFrame(rows)


def category_counts(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    categorical = [column for column, level in LEVEL.items() if level in {"binary", "categorical", "ordinal"} and column in frame]
    for column in categorical:
        for site, group in frame.groupby("site", sort=False):
            counts = group[column].value_counts(dropna=False)
            for value, count in counts.items():
                rows.append(
                    {
                        "site": site,
                        "variable": column,
                        "value": "missing" if pd.isna(value) else str(value),
                        "n": int(count),
                    }
                )
    return pd.DataFrame(rows)


def audit_frame(frame: pd.DataFrame, qmarks: pd.DataFrame, zeros: pd.DataFrame) -> pd.DataFrame:
    """Record problems that are already in the source files. The files stay the ground truth."""
    findings: list[dict] = []

    def add(check: str, severity: str, site: str, detail: str, n: int) -> None:
        findings.append({"check": check, "severity": severity, "site": site, "n": int(n), "detail": detail})

    expected = {"Cleveland": 303, "Hungarian": 294, "Switzerland": 123, "VA": 200}
    for site, n_expected in expected.items():
        n_found = int((frame["site"] == site).sum())
        if n_found != n_expected:
            add(
                "row_count",
                "error",
                site,
                f"Expected {n_expected} processed rows and found {n_found}.",
                n_found,
            )
        else:
            add("row_count", "info", site, f"{n_found} processed rows, matching the UCI documentation.", n_found)

    for _, row in zeros.iterrows():
        if row["n_chol_zero"]:
            add(
                "cholesterol_zero",
                "warning",
                row["site"],
                "Cholesterol was recorded as 0. This study sets those entries to missing, as specified.",
                row["n_chol_zero"],
            )
    q_total = int(qmarks["n_question_mark"].sum())
    add(
        "question_marks",
        "info",
        "All sites",
        "The processed files use '?' for missing values. Those cells are read as missing.",
        q_total,
    )

    bp = frame["trestbps"]
    n_bp_zero = int(((bp == 0) | (bp < 0)).sum())
    if n_bp_zero:
        sites = sorted(frame.loc[(bp == 0) | (bp < 0), "site"].unique())
        add(
            "blood_pressure_nonpositive",
            "warning",
            ", ".join(sites),
            "Resting blood pressure is 0 or negative. It is left as recorded and excluded from unit injection because a multiplicative conversion of 0 stays 0.",
            n_bp_zero,
        )

    oldpeak = frame["oldpeak"]
    n_neg = int((oldpeak < 0).sum())
    if n_neg:
        sites = sorted(frame.loc[oldpeak < 0, "site"].dropna().unique())
        add(
            "negative_oldpeak",
            "warning",
            ", ".join(sites),
            "ST depression (oldpeak) is negative for some rows. Values are left unchanged.",
            n_neg,
        )

    for site, group in frame.groupby("site"):
        levels = sorted(int(value) for value in group["num"].dropna().unique())
        add(
            "num_coding",
            "warning" if levels == [0, 1] and site == "Hungarian" else "info",
            site,
            f"Observed num codes: {levels}. The binary target is num > 0.",
            int(len(group)),
        )

    for column in ("slope", "ca", "thal"):
        for site, group in frame.groupby("site"):
            n_missing = int(group[column].isna().sum())
            share = n_missing / len(group)
            if share >= 0.2:
                add(
                    "high_missingness",
                    "warning",
                    site,
                    f"{column} is missing for {n_missing} of {len(group)} rows ({share:.0%}). The model excludes slope, ca, and thal.",
                    n_missing,
                )

    low_chol = frame["chol"].dropna()
    n_low = int((low_chol < 100).sum())
    if n_low:
        add(
            "low_cholesterol",
            "info",
            "All sites",
            "Some positive cholesterol values are under 100 mg/dL. They stay in the data. The recorded-unit range used for detection starts at 50 mg/dL so these are not called unit errors.",
            n_low,
        )

    feature_block = frame[FEATURES].copy()
    n_dup = int(feature_block.duplicated().sum())
    add(
        "duplicate_feature_rows",
        "info" if n_dup == 0 else "warning",
        "All sites",
        "Duplicate rows among the model features, including the synthetic weight column.",
        n_dup,
    )

    swiss = frame.loc[frame["site"] == "Switzerland", "chol"]
    if len(swiss) and swiss.isna().all():
        add(
            "switzerland_cholesterol",
            "warning",
            "Switzerland",
            "After treating 0 as missing, Switzerland has no cholesterol values. Summaries and detectors skip that empty group.",
            int(len(swiss)),
        )

    n_disease = int(frame["disease"].sum())
    add(
        "target",
        "info",
        "All sites",
        f"Target disease = (num > 0). {n_disease} of {len(frame)} rows are positive.",
        n_disease,
    )
    add(
        "synthetic_weight",
        "info",
        "All sites",
        "weight_kg is synthetic, generated with a fixed seed from age and sex plus noise, then clipped to 48–125 kg. It is labelled as synthetic everywhere it appears.",
        int(len(frame)),
    )
    return pd.DataFrame(findings)


def eligible_mask(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return np.isfinite(array) & (array > 0)
