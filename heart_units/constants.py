"""Fixed study design: units, ranges, models, and seeds."""

from __future__ import annotations

from dataclasses import dataclass


# Assignment constants. Cholesterol uses the stated divisor 38.67.
# Blood pressure uses the stated multiplier 0.133322 (mmHg to kPa).
# Weight uses the avoirdupois pound: 1 kg = 2.20462 lb.
CHOL_MGDL_PER_MMOL = 38.67
BP_KPA_PER_MMHG = 0.133322
LB_PER_KG = 2.20462

# Column-level metadata alarms when more than this share of positive values
# fall outside the declared unit's plausible range.
METADATA_OUTSIDE_ALARM = 0.02

# Site-median ratio must sit within ±15% of the pre-specified factor.
SITE_RATIO_TOLERANCE = 0.15
SITE_MIN_TRAIN = 8

# Mixture on log values: separation must be close to |log(factor)|.
MIXTURE_SEP_TOLERANCE = 0.30
MIXTURE_MIN_TRAIN = 40
MIXTURE_WEAK = 0.60
MIXTURE_STRONG = 0.85

N_REPEATS = 30
TEST_SIZE = 0.25
SPLIT_SEED_BASE = 20260322
WEIGHT_SEED = 20260322

PERCENTS = (0, 1, 5, 10, 25, 50)
MODES = ("random_row", "whole_site")

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "weight_kg",
]
EXCLUDED_FROM_MODEL = ("slope", "ca", "thal", "site")

N_ESTIMATORS = 100
RF_MAX_DEPTH = 12
RF_MIN_LEAF = 2
KNN_NEIGHBORS = 5
LR_MAX_ITER = 1000
N_PERM_REPEATS = 3

RAW_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

SITE_FILES = {
    "Cleveland": "processed.cleveland.data",
    "Hungarian": "processed.hungarian.data",
    "Switzerland": "processed.switzerland.data",
    "VA": "processed.va.data",
}

SITE_URLS = {
    "Cleveland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "Hungarian": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data",
    "Switzerland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data",
    "VA": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data",
}

MODEL_NAMES = ("majority", "logistic_regression", "knn", "random_forest")
MODEL_LABELS = {
    "majority": "Majority class",
    "logistic_regression": "Logistic regression",
    "knn": "k-nearest neighbours",
    "random_forest": "Random forest",
}
SETTINGS = (
    "clean_clean",
    "corrupted_corrupted",
    "fixed_fixed",
    "corrupted_train_clean_test",
    "clean_train_corrupted_test",
    "fixed_train_clean_test",
    "clean_train_fixed_test",
)
SETTING_LABELS = {
    "clean_clean": "Clean train, clean test",
    "corrupted_corrupted": "Corrupted train, corrupted test",
    "fixed_fixed": "Fixed train, fixed test",
    "corrupted_train_clean_test": "Corrupted train, clean test",
    "clean_train_corrupted_test": "Clean train, corrupted test",
    "fixed_train_clean_test": "Fixed train, clean test",
    "clean_train_fixed_test": "Clean train, fixed test",
}
SETTING_VERSIONS = {
    "clean_clean": ("clean", "clean"),
    "corrupted_corrupted": ("corrupted", "corrupted"),
    "fixed_fixed": ("fixed", "fixed"),
    "corrupted_train_clean_test": ("corrupted", "clean"),
    "clean_train_corrupted_test": ("clean", "corrupted"),
    "fixed_train_clean_test": ("fixed", "clean"),
    "clean_train_fixed_test": ("clean", "fixed"),
}
# Permutation importance is computed for these comparisons. Coefficients are stored for every logistic model.
IMPORTANCE_SETTINGS = (
    "clean_clean",
    "corrupted_corrupted",
    "fixed_fixed",
    "corrupted_train_clean_test",
    "clean_train_corrupted_test",
)
METRICS = ("roc_auc", "f1", "accuracy")

CONTINUOUS_COLUMNS = ("age", "trestbps", "chol", "thalach", "oldpeak", "weight_kg")


@dataclass(frozen=True)
class VariableSpec:
    key: str
    label: str
    original_unit: str
    alternate_unit: str
    factor: float
    original_range: tuple[float, float]
    alternate_range: tuple[float, float]
    synthetic: bool
    description: str


VARIABLES: dict[str, VariableSpec] = {
    "chol": VariableSpec(
        key="chol",
        label="Cholesterol",
        original_unit="mg/dL",
        alternate_unit="mmol/L",
        factor=1.0 / CHOL_MGDL_PER_MMOL,
        original_range=(50.0, 700.0),
        alternate_range=(1.5, 20.0),
        synthetic=False,
        description="Serum cholesterol. Injection divides mg/dL by 38.67 to imitate mmol/L.",
    ),
    "trestbps": VariableSpec(
        key="trestbps",
        label="Resting blood pressure",
        original_unit="mmHg",
        alternate_unit="kPa",
        factor=BP_KPA_PER_MMHG,
        original_range=(70.0, 250.0),
        alternate_range=(8.0, 35.0),
        synthetic=False,
        description="Resting blood pressure on admission. Injection multiplies mmHg by 0.133322 to imitate kPa.",
    ),
    "weight_kg": VariableSpec(
        key="weight_kg",
        label="Weight (synthetic)",
        original_unit="kg",
        alternate_unit="lb",
        factor=LB_PER_KG,
        original_range=(40.0, 180.0),
        alternate_range=(88.0, 400.0),
        synthetic=True,
        description=(
            "Synthetic body weight in kilograms, clearly not a UCI measurement. "
            "Injection multiplies by 2.20462 to imitate pounds. "
            "The kg and lb ranges overlap, so many converted values are ambiguous."
        ),
    ),
}


def split_seed(repeat: int) -> int:
    """Train/test seed. Shared by every variable, fraction, and mode at this repeat."""
    if repeat < 0:
        raise ValueError("repeat must be non-negative")
    return SPLIT_SEED_BASE + int(repeat)


def corrupt_seed(variable: str, percent: int, mode: str, repeat: int) -> int:
    """Corruption seed. Independent of the train/test seed. Fits in 32 bits."""
    import hashlib

    payload = f"{variable}|{int(percent)}|{mode}|{int(repeat)}|corrupt-v1".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
