"""Train/test matrices and the four classifiers.

Imputers and scalers are fit on the training rows only. The caller is responsible
for splitting before any detection statistic is fit.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from heart_units.constants import (
    CONTINUOUS_COLUMNS,
    FEATURES,
    KNN_NEIGHBORS,
    LR_MAX_ITER,
    N_ESTIMATORS,
    N_PERM_REPEATS,
    RF_MAX_DEPTH,
    RF_MIN_LEAF,
)

CP_LEVELS = (1, 2, 3, 4)
RESTECG_LEVELS = (0, 1, 2)
BINARY = ("sex", "fbs", "exang")
CONTINUOUS = tuple(CONTINUOUS_COLUMNS)


def _fill_value(values: np.ndarray, how: str) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    if how == "median":
        return float(np.median(finite))
    levels, counts = np.unique(finite, return_counts=True)
    return float(levels[int(np.argmax(counts))])


def _impute(train: np.ndarray, test: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    fill = _fill_value(train, how)
    train_out = np.array(train, dtype=float, copy=True)
    test_out = np.array(test, dtype=float, copy=True)
    train_out[~np.isfinite(train_out)] = fill
    test_out[~np.isfinite(test_out)] = fill
    return train_out, test_out


def _one_hot(train: np.ndarray, test: np.ndarray, levels: tuple[int, ...], prefix: str) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    names = []
    train_cols = []
    test_cols = []
    # Drop the first level so logistic coefficients have a reference category.
    for level in levels[1:]:
        names.append(f"{prefix}_{level}")
        train_cols.append((train == level).astype(float))
        test_cols.append((test == level).astype(float))
    return train_cols, test_cols, names


def preprocess(
    train_columns: dict[str, np.ndarray],
    test_columns: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Median-impute continuous columns, mode-impute the rest, then one-hot encode cp and restecg."""
    names: list[str] = []
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for name in CONTINUOUS:
        train, test = _impute(train_columns[name], test_columns[name], "median")
        names.append(name)
        train_parts.append(train)
        test_parts.append(test)
    for name in BINARY:
        train, test = _impute(train_columns[name], test_columns[name], "mode")
        names.append(name)
        train_parts.append(train)
        test_parts.append(test)
    cp_train, cp_test = _impute(train_columns["cp"], test_columns["cp"], "mode")
    ecg_train, ecg_test = _impute(train_columns["restecg"], test_columns["restecg"], "mode")
    for train_cols, test_cols, hot_names in (
        _one_hot(cp_train, cp_test, CP_LEVELS, "cp"),
        _one_hot(ecg_train, ecg_test, RESTECG_LEVELS, "restecg"),
    ):
        names.extend(hot_names)
        train_parts.extend(train_cols)
        test_parts.extend(test_cols)
    x_train = np.column_stack(train_parts)
    x_test = np.column_stack(test_parts)
    return x_train, x_test, names


def design_matrices(
    base_columns: dict[str, np.ndarray],
    variable: str,
    values: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    values = np.asarray(values, dtype=float)
    train = {name: np.asarray(column, dtype=float)[train_idx] for name, column in base_columns.items()}
    test = {name: np.asarray(column, dtype=float)[test_idx] for name, column in base_columns.items()}
    train[variable] = values[train_idx]
    test[variable] = values[test_idx]
    return preprocess(train, test)


def scale_continuous(
    x_train: np.ndarray,
    x_test: np.ndarray,
    names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    train = np.array(x_train, dtype=float, copy=True)
    test = np.array(x_test, dtype=float, copy=True)
    continuous = set(CONTINUOUS)
    for index, name in enumerate(names):
        if name not in continuous:
            continue
        mu = float(np.mean(train[:, index]))
        sd = float(np.std(train[:, index]))
        if not np.isfinite(sd) or sd < 1e-8:
            sd = 1.0
        train[:, index] = (train[:, index] - mu) / sd
        test[:, index] = (test[:, index] - mu) / sd
    return train, test


def _scores(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": np.nan,
    }
    if len(np.unique(y_true)) > 1 and np.isfinite(y_score).all():
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            out["roc_auc"] = np.nan
    return out


def _importance(estimator, x_test, y_test, names: list[str], seed: int) -> list[dict]:
    try:
        result = permutation_importance(
            estimator,
            x_test,
            y_test,
            n_repeats=N_PERM_REPEATS,
            random_state=seed,
            scoring="roc_auc",
            n_jobs=1,
        )
    except ValueError:
        return []
    rows = []
    for index, name in enumerate(names):
        rows.append(
            {
                "feature": name,
                "importance_mean": float(result.importances_mean[index]),
                "importance_std": float(result.importances_std[index]),
            }
        )
    return rows


def evaluate_models(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    names: list[str],
    seed: int,
    importance: bool,
) -> list[dict]:
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    prevalence = float(np.mean(y_train)) if y_train.size else np.nan
    majority = int(prevalence >= 0.5) if np.isfinite(prevalence) else 0
    constant = np.full(y_test.shape, prevalence if np.isfinite(prevalence) else 0.5)
    hard = np.full(y_test.shape, majority, dtype=int)
    results = [
        {
            "model": "majority",
            "fit_note": "Predicts the training majority class. The score is the training prevalence, so ROC-AUC is 0.5 when both classes are present.",
            "coefficients": [],
            "importances": [],
            "train_prevalence": prevalence,
            **_scores(y_test, hard, constant),
        }
    ]

    scaled_train, scaled_test = scale_continuous(x_train, x_test, names)
    logistic = LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=LR_MAX_ITER, random_state=seed)
    logistic.fit(scaled_train, y_train)
    note = ""
    if np.max(logistic.n_iter_) >= LR_MAX_ITER:
        note = "Logistic regression stopped at max_iter."
    coefficients = [{"feature": "intercept", "coefficient": float(logistic.intercept_[0]), "odds_ratio": float(np.exp(logistic.intercept_[0]))}]
    for name, coef in zip(names, logistic.coef_.ravel()):
        coefficients.append({"feature": name, "coefficient": float(coef), "odds_ratio": float(np.exp(coef))})
    logistic_score = logistic.predict_proba(scaled_test)[:, 1]
    results.append(
        {
            "model": "logistic_regression",
            "fit_note": note,
            "coefficients": coefficients,
            "importances": _importance(logistic, scaled_test, y_test, names, seed) if importance else [],
            "train_prevalence": prevalence,
            **_scores(y_test, logistic.predict(scaled_test), logistic_score),
        }
    )

    knn = KNeighborsClassifier(n_neighbors=min(KNN_NEIGHBORS, len(y_train)))
    knn.fit(scaled_train, y_train)
    knn_score = knn.predict_proba(scaled_test)[:, 1]
    results.append(
        {
            "model": "knn",
            "fit_note": "",
            "coefficients": [],
            "importances": _importance(knn, scaled_test, y_test, names, seed) if importance else [],
            "train_prevalence": prevalence,
            **_scores(y_test, knn.predict(scaled_test), knn_score),
        }
    )

    forest = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_LEAF,
        random_state=seed,
        n_jobs=1,
    )
    forest.fit(x_train, y_train)
    forest_score = forest.predict_proba(x_test)[:, 1]
    results.append(
        {
            "model": "random_forest",
            "fit_note": "",
            "coefficients": [],
            "importances": _importance(forest, x_test, y_test, names, seed) if importance else [],
            "train_prevalence": prevalence,
            **_scores(y_test, forest.predict(x_test), forest_score),
        }
    )
    return results


def feature_list() -> list[str]:
    return list(FEATURES)
