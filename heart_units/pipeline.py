"""Run the full unit-inconsistency study and save it."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import platform
import traceback
from datetime import datetime
from importlib import metadata
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from heart_units.constants import (
    FEATURES,
    IMPORTANCE_SETTINGS,
    MODES,
    MODEL_NAMES,
    N_REPEATS,
    PERCENTS,
    SETTING_VERSIONS,
    SETTINGS,
    TEST_SIZE,
    VARIABLES,
    corrupt_seed,
    split_seed,
)
from heart_units.convert import apply_automatic, apply_decisions, post_fix_metrics
from heart_units.corrupt import inject_unit_errors
from heart_units.data import RESULTS_DIR, load_heart_data
from heart_units.detect import detect_unit_errors, metadata_check, score_detection
from heart_units.models import design_matrices, evaluate_models
from heart_units.stats import (
    condition_record,
    correlation_records,
    paired_comparisons,
    prefer_reviewed,
    summarise_values,
    theory_record,
)
from heart_units.storage import StudyStore, write_settings
from heart_units.stress import STRESS_SCENARIOS, run_stress

_STATE: dict = {}
FRAME_NAMES = (
    "scenarios",
    "model_scores",
    "coefficients",
    "importances",
    "detection_scores",
    "variable_stats",
    "correlations",
    "theory",
    "change_log",
    "metadata_checks",
)
CORR_COLUMNS = (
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
)


def make_splits(y: np.ndarray, repeats: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    splits = {}
    indices = np.arange(len(y))
    for repeat in repeats:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=split_seed(repeat),
        )
        splits[int(repeat)] = (np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int))
    return splits


def build_state(frame: pd.DataFrame, repeats: list[int]) -> dict:
    y = frame["disease"].to_numpy(dtype=int)
    return {
        "columns": {name: frame[name].to_numpy(dtype=float) for name in FEATURES},
        "y": y,
        "sites": frame["site"].astype(str).to_numpy(),
        "row_id": frame["row_id"].to_numpy(dtype=int),
        "splits": make_splits(y, repeats),
        "repeats": [int(repeat) for repeat in repeats],
        "n": int(len(frame)),
    }


def _fingerprint(values: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> str:
    digest = hashlib.sha1()
    digest.update(np.ascontiguousarray(values[train_idx], dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(values[test_idx], dtype=np.float64).tobytes())
    return digest.hexdigest()


def _detection_row(split_name: str, rows: np.ndarray, flag, action, mask, original, fixed, detection) -> dict:
    scored = score_detection(flag, mask, rows)
    auto = score_detection(np.asarray(action == "auto"), mask, rows)
    fixed_error = post_fix_metrics(original, fixed, mask, rows)
    classes = np.asarray(detection.range_class)[rows]
    actions = np.asarray(action)[rows]
    return {
        "split": split_name,
        "n_eligible": scored["n_rows"],
        "n_positive": scored["n_positive"],
        "tp": scored["tp"],
        "fp": scored["fp"],
        "fn": scored["fn"],
        "tn": scored["tn"],
        "precision": scored["precision"],
        "recall": scored["recall"],
        "fpr": scored["fpr"],
        "false_alarms": scored["false_alarms"],
        "auto_precision": auto["precision"],
        "auto_recall": auto["recall"],
        "auto_fp": auto["fp"],
        "n_auto": int(np.sum(actions == "auto")),
        "n_review": int(np.sum(actions == "review")),
        "n_ambiguous_range": int(np.sum(classes == "both")),
        "reference_median": detection.reference_median,
        "reference_suspect": int(detection.reference_suspect),
        "mixture_fitted": int(detection.mixture_fitted),
        "mixture_separation": detection.mixture_separation if detection.mixture_separation is not None else np.nan,
        "mixture_expected": detection.mixture_expected if detection.mixture_expected is not None else np.nan,
        "mixture_weight": detection.mixture_weight if detection.mixture_weight is not None else np.nan,
        **fixed_error,
    }


def run_repeat(
    state: dict,
    variable: str,
    percent: int,
    mode: str,
    repeat: int,
    decisions: dict[int, str] | None = None,
    source: str = "automatic",
    model_cache: dict | None = None,
) -> dict[str, list]:
    spec = VARIABLES[variable]
    frame = pd.DataFrame({name: state["columns"][name] for name in FEATURES})
    frame["site"] = state["sites"]
    timings = {"inject": 0.0, "detect": 0.0, "convert": 0.0, "statistics": 0.0, "models": 0.0}
    started = perf_counter()
    injection = inject_unit_errors(frame, variable, int(percent), mode, corrupt_seed(variable, int(percent), mode, repeat))
    original = state["columns"][variable]
    timings["inject"] += perf_counter() - started
    train_idx, test_idx = state["splits"][int(repeat)]
    started = perf_counter()
    detection = detect_unit_errors(injection.values, state["sites"], train_idx, spec)
    timings["detect"] += perf_counter() - started
    split = np.full(state["n"], "train", dtype=object)
    split[test_idx] = "test"
    started = perf_counter()
    fixed, logs = apply_automatic(original, injection.values, detection, spec, state["row_id"], state["sites"], split)
    if decisions:
        fixed, decision_logs = apply_decisions(
            injection.values,
            fixed,
            detection,
            spec,
            decisions,
            state["row_id"],
            state["sites"],
            split,
            original,
        )
        logs.extend(decision_logs)
    timings["convert"] += perf_counter() - started
    eligible = np.flatnonzero(np.isfinite(original) & (original > 0))
    theory = theory_record(original, injection.values, injection.mask, eligible, spec.factor, mode)
    if not np.isfinite(theory["algebra_gap"]) or abs(theory["algebra_gap"]) > 1e-5:
        raise RuntimeError(f"Algebraic mean check failed by {theory['algebra_gap']} for {variable} {percent} {mode}.")

    versions = {"clean": original, "corrupted": injection.values, "fixed": fixed}
    cache = model_cache if model_cache is not None else {}
    started = perf_counter()
    score_rows: list[dict] = []
    coef_rows: list[dict] = []
    importance_rows: list[dict] = []
    base = {
        "source": source,
        "variable": variable,
        "percent": int(percent),
        "mode": mode,
        "repeat": int(repeat),
        "split_seed": split_seed(repeat),
    }
    for setting in SETTINGS:
        train_name, test_name = SETTING_VERSIONS[setting]
        train_values = versions[train_name]
        test_values = versions[test_name]
        # The design uses one column version on each side. When both sides match a cached fit, reuse it.
        key = (
            variable,
            _fingerprint(train_values, train_idx, train_idx),
            _fingerprint(test_values, test_idx, test_idx),
        )
        need_importance = setting in IMPORTANCE_SETTINGS
        cached = cache.get(key)
        if cached is not None and (cached["importance"] or not need_importance):
            fitted = cached["results"]
        else:
            if train_name == test_name:
                x_train, x_test, names = design_matrices(
                    state["columns"], variable, train_values, train_idx, test_idx
                )
            else:
                x_train, x_test, names = _mixed_design(
                    state, variable, train_values, test_values, train_idx, test_idx
                )
            fitted = evaluate_models(
                x_train,
                x_test,
                state["y"][train_idx],
                state["y"][test_idx],
                names,
                split_seed(repeat),
                importance=need_importance,
            )
            cache[key] = {"results": fitted, "importance": need_importance}
        for item in fitted:
            score_rows.append(
                {
                    **base,
                    "model": item["model"],
                    "setting": setting,
                    "roc_auc": item["roc_auc"],
                    "f1": item["f1"],
                    "accuracy": item["accuracy"],
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "train_prevalence": item["train_prevalence"],
                    "fit_note": item["fit_note"],
                }
            )
            if item["model"] == "logistic_regression":
                for coef in item["coefficients"]:
                    coef_rows.append({**base, "model": item["model"], "setting": setting, **coef})
            if need_importance:
                for importance in item["importances"]:
                    importance_rows.append({**base, "model": item["model"], "setting": setting, **importance})
    timings["models"] += perf_counter() - started
    started = perf_counter()

    stat_rows = []
    corr_rows = []
    others = {name: state["columns"][name] for name in CORR_COLUMNS}
    others["disease"] = state["y"].astype(float)
    for condition, values in versions.items():
        record = condition_record(values, state["y"], eligible, condition)
        stat_rows.append({**base, **record})
        for corr in correlation_records(values, others, eligible, condition, variable):
            corr_rows.append({**base, **corr})
    theory_row = {**base, "corrupt_seed": corrupt_seed(variable, int(percent), mode, repeat), **theory}

    test_rows = np.intersect1d(eligible, test_idx)
    train_rows = np.intersect1d(eligible, train_idx)
    detection_rows = []
    for split_name, rows in (("train", train_rows), ("test", test_rows), ("all", eligible)):
        detection_rows.append(
            {
                **base,
                **_detection_row(split_name, rows, detection.flag, detection.action, injection.mask, original, fixed, detection),
            }
        )
    meta_rows = []
    label_cases = (
        ("correct", spec.original_unit),
        ("missing", None),
        ("wrong", spec.alternate_unit),
    )
    for case, declared in label_cases:
        checked = metadata_check(injection.values, declared, spec)
        meta_rows.append(
            {
                **base,
                "label_case": case,
                "declared_unit": checked["declared_unit"],
                "label_status": checked["label_status"],
                "status": checked["status"],
                "alarm": int(checked["alarm"]),
                "value_conflict": int(checked["value_conflict"]),
                "fraction_inside_declared": checked["fraction_inside_declared"],
                "fraction_outside_declared": checked["fraction_outside_declared"],
                "fraction_inside_original": checked["fraction_inside_original"],
                "fraction_inside_alternate": checked["fraction_inside_alternate"],
                "n_positive": checked["n_positive"],
                "reason": checked["reason"],
            }
        )
    for row in logs:
        row.update(base)
    scenario = {
        **base,
        "corrupt_seed": corrupt_seed(variable, int(percent), mode, repeat),
        "factor": spec.factor,
        "n_eligible": injection.n_eligible,
        "n_changed": injection.n_changed,
        "realized_fraction": injection.realized_fraction,
        "sites": ",".join(injection.sites),
        "reference_median": detection.reference_median,
        "reference_suspect": int(detection.reference_suspect),
        "mixture_fitted": int(detection.mixture_fitted),
        "mixture_separation": detection.mixture_separation if detection.mixture_separation is not None else np.nan,
        "mixture_expected": detection.mixture_expected if detection.mixture_expected is not None else np.nan,
        "mixture_weight": detection.mixture_weight if detection.mixture_weight is not None else np.nan,
        "site_vote": json.dumps({key: bool(value) for key, value in detection.site_vote.items()}),
        "site_median": json.dumps(detection.site_median),
    }
    timings["statistics"] += perf_counter() - started
    return {
        "scenarios": [scenario],
        "model_scores": score_rows,
        "coefficients": coef_rows,
        "importances": importance_rows,
        "detection_scores": detection_rows,
        "variable_stats": stat_rows,
        "correlations": corr_rows,
        "theory": [theory_row],
        "change_log": logs,
        "metadata_checks": meta_rows,
        "_timings": timings,
    }


def _mixed_design(state, variable, train_values, test_values, train_idx, test_idx):
    train_columns = {name: np.asarray(state["columns"][name], dtype=float)[train_idx] for name in FEATURES}
    test_columns = {name: np.asarray(state["columns"][name], dtype=float)[test_idx] for name in FEATURES}
    train_columns[variable] = np.asarray(train_values, dtype=float)[train_idx]
    test_columns[variable] = np.asarray(test_values, dtype=float)[test_idx]
    from heart_units.models import preprocess

    return preprocess(train_columns, test_columns)


def _run_task(task: tuple) -> dict:
    variable, percent, mode = task
    try:
        cache: dict = {}
        pieces = {name: [] for name in FRAME_NAMES}
        stage_seconds = {"inject": 0.0, "detect": 0.0, "convert": 0.0, "statistics": 0.0, "models": 0.0}
        started = perf_counter()
        for repeat in _STATE["repeats"]:
            result = run_repeat(_STATE, variable, int(percent), mode, int(repeat), model_cache=cache)
            for name in FRAME_NAMES:
                pieces[name].extend(result[name])
            for stage, seconds in result["_timings"].items():
                stage_seconds[stage] += float(seconds)
        frames = {name: pd.DataFrame(rows) for name, rows in pieces.items()}
        return {
            "frames": frames,
            "seconds": perf_counter() - started,
            "stage_seconds": stage_seconds,
            "task": task,
        }
    except Exception as exc:
        detail = traceback.format_exc()
        raise RuntimeError(f"{variable} {percent}% {mode} failed: {exc}\n{detail}") from exc


def _init_worker(state: dict) -> None:
    global _STATE
    _STATE = state


def _concat(parts: dict[str, list[pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    frames = {}
    for name, items in parts.items():
        items = [item for item in items if item is not None and not item.empty]
        frames[name] = pd.concat(items, ignore_index=True) if items else pd.DataFrame()
    return frames


def _package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "plotly", "streamlit"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def summarise_run(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    scores = frames.get("model_scores", pd.DataFrame())
    if "source" in scores.columns:
        scores = prefer_reviewed(scores)
    detection = frames.get("detection_scores", pd.DataFrame())
    if "source" in detection.columns:
        detection = prefer_reviewed(detection)
    metric_summary = summarise_values(
        scores,
        ["variable", "percent", "mode", "model", "setting"],
        ["roc_auc", "f1", "accuracy"],
    )
    detection_summary = summarise_values(
        detection,
        ["variable", "percent", "mode", "split"],
        [
            "precision",
            "recall",
            "fpr",
            "false_alarms",
            "auto_precision",
            "auto_recall",
            "post_fix_mae",
            "post_fix_residual_rate",
            "post_fix_false_change_rate",
            "n_auto",
            "n_review",
            "n_ambiguous_range",
        ],
    )
    return {
        "paired_comparisons": paired_comparisons(scores),
        "metric_summary": metric_summary,
        "detection_summary": detection_summary,
    }


def run_all(
    progress=None,
    workers: int | None = None,
    variables: list[str] | None = None,
    percents: list[int] | None = None,
    modes: list[str] | None = None,
    repeats: list[int] | None = None,
    persist: bool = True,
    results_dir=None,
) -> str | dict[str, pd.DataFrame]:
    """Run every requested scenario. With persist=True, save SQLite and CSV and return the run id."""
    mp.freeze_support()
    root = RESULTS_DIR if results_dir is None else results_dir
    t_load = perf_counter()
    loaded = load_heart_data()
    load_seconds = perf_counter() - t_load
    chosen_variables = list(variables) if variables is not None else list(VARIABLES)
    chosen_percents = list(percents) if percents is not None else list(PERCENTS)
    chosen_modes = list(modes) if modes is not None else list(MODES)
    chosen_repeats = list(repeats) if repeats is not None else list(range(N_REPEATS))
    for name in chosen_variables:
        if name not in VARIABLES:
            raise KeyError(name)
    state = build_state(loaded.frame, chosen_repeats)
    tasks = [(variable, int(percent), mode) for variable in chosen_variables for percent in chosen_percents for mode in chosen_modes]
    if workers is None:
        workers = max(1, min(8, (mp.cpu_count() or 2) - 2))
    workers = max(1, min(int(workers), len(tasks)))

    def report(done: int, text: str) -> None:
        if progress is not None:
            progress(done, len(tasks), text)
        else:
            print(text, flush=True)

    report(0, f"Loaded {len(loaded.frame)} rows. Running {len(tasks)} scenarios on {workers} workers.")
    parts = {name: [] for name in FRAME_NAMES}
    task_seconds = []
    stage_totals = {"inject": 0.0, "detect": 0.0, "convert": 0.0, "statistics": 0.0, "models": 0.0}
    t_compute = perf_counter()
    if workers == 1:
        _init_worker(state)
        for index, task in enumerate(tasks, start=1):
            output = _run_task(task)
            for name, frame in output["frames"].items():
                parts[name].append(frame)
            task_seconds.append({"stage": f"scenario:{task[0]}:{task[1]}:{task[2]}", "seconds": output["seconds"], "detail": "worker time for every repeat in this scenario"})
            for stage, seconds in output["stage_seconds"].items():
                stage_totals[stage] += float(seconds)
            report(index, f"Finished {task[0]} at {task[1]}% ({task[2]}), {index} of {len(tasks)}.")
    else:
        context = mp.get_context("spawn")
        with context.Pool(processes=workers, initializer=_init_worker, initargs=(state,)) as pool:
            for index, output in enumerate(pool.imap_unordered(_run_task, tasks), start=1):
                for name, frame in output["frames"].items():
                    parts[name].append(frame)
                task = output["task"]
                task_seconds.append({"stage": f"scenario:{task[0]}:{task[1]}:{task[2]}", "seconds": output["seconds"], "detail": "worker time for every repeat in this scenario"})
                for stage, seconds in output["stage_seconds"].items():
                    stage_totals[stage] += float(seconds)
                report(index, f"Finished {task[0]} at {task[1]}% ({task[2]}), {index} of {len(tasks)}.")
    compute_seconds = perf_counter() - t_compute
    frames = _concat(parts)
    for frame in frames.values():
        if not frame.empty and "source" not in frame.columns:
            frame.insert(0, "source", "automatic")
    report(len(tasks), "Running stress scenarios on the same splits, seeds, and models.")
    t_stress = perf_counter()
    frames.update(run_stress(state))
    stress_seconds = perf_counter() - t_stress
    summaries = summarise_run(frames)
    runtime_rows = [
        {"stage": "load_validate", "seconds": load_seconds, "detail": "wall clock; " + loaded.source},
        {"stage": "compute_wall_clock", "seconds": compute_seconds, "detail": f"wall clock for {len(tasks)} scenarios, {len(chosen_repeats)} repeats, {workers} workers"},
        {"stage": "inject", "seconds": stage_totals["inject"], "detail": "sum of worker time across scenarios"},
        {"stage": "detect", "seconds": stage_totals["detect"], "detail": "sum of worker time across scenarios"},
        {"stage": "convert", "seconds": stage_totals["convert"], "detail": "sum of worker time across scenarios"},
        {"stage": "statistics", "seconds": stage_totals["statistics"], "detail": "sum of worker time across scenarios"},
        {"stage": "models", "seconds": stage_totals["models"], "detail": "sum of worker time across scenarios"},
        {"stage": "stress", "seconds": stress_seconds, "detail": "clean training rows, whole test set converted; existing detector and the inverse-range rule"},
        *task_seconds,
    ]
    if not persist:
        frames["audit"] = loaded.audit
        frames["site_summary"] = loaded.site_summary
        frames["missingness"] = loaded.missingness
        frames["runtimes"] = pd.DataFrame(runtime_rows)
        frames.update(summaries)
        return frames

    t_save = perf_counter()
    run_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    for frame in frames.values():
        if not frame.empty:
            frame.insert(0, "run_id", run_id)
    audit = loaded.audit.copy()
    audit.insert(0, "run_id", run_id)
    site_summary = loaded.site_summary.copy()
    site_summary.insert(0, "run_id", run_id)
    missingness = loaded.missingness.copy()
    missingness.insert(0, "run_id", run_id)
    frames["audit"] = audit
    frames["site_summary"] = site_summary
    frames["missingness"] = missingness
    settings = {
        "run_id": run_id,
        "created_at": created_at,
        "variables": chosen_variables,
        "percents": chosen_percents,
        "modes": chosen_modes,
        "repeats": chosen_repeats,
        "test_size": TEST_SIZE,
        "models": list(MODEL_NAMES),
        "features": list(FEATURES),
        "excluded": ["slope", "ca", "thal", "site"],
        "target": "disease = (num > 0)",
        "factors": {key: spec.factor for key, spec in VARIABLES.items()},
        "ranges": {
            key: {"original": spec.original_range, "alternate": spec.alternate_range, "original_unit": spec.original_unit, "alternate_unit": spec.alternate_unit}
            for key, spec in VARIABLES.items()
        },
        "file_sha256": loaded.file_sha256,
        "n_rows": int(len(loaded.frame)),
        "versions": _package_versions(),
        "importance_settings": list(IMPORTANCE_SETTINGS),
        "split_protocol": "Stratified 75/25 split before imputers, scalers, and detection statistics. The detector does not receive the corruption mask.",
        "stress_scenarios": [
            {"key": item.key, "label": item.label, "factors": item.factors}
            for item in STRESS_SCENARIOS
        ],
        "stress_protocol": (
            "Train on the clean split. Apply each scenario to every test-set value. "
            "Detect and repair with the existing rules, then again with the inverse-conversion range rule. "
            "That rule is not used for the fraction-injection scenarios."
        ),
    }
    store = StudyStore(root / "study.sqlite")
    for name, frame in frames.items():
        store.write_frame(name, frame)
    save_seconds = perf_counter() - t_save
    runtime_rows.append({"stage": "persist", "seconds": save_seconds, "detail": "sqlite and csv"})
    runtime = pd.DataFrame(runtime_rows)
    runtime.insert(0, "run_id", run_id)
    store.write_frame("runtimes", runtime)
    store.write_frame("review_decisions", pd.DataFrame(columns=["run_id", "variable", "percent", "mode", "repeat", "row_id", "decision", "old_value", "new_value", "created_at"]))
    total = {
        "load_validate": load_seconds,
        "compute": compute_seconds,
        "persist": save_seconds,
        "workers": workers,
        "scenarios": len(tasks),
        "repeats": len(chosen_repeats),
    }
    store.create_run(run_id, created_at, len(loaded.frame), settings, total)
    folder = root / run_id
    write_settings(folder, settings)
    extra = summarise_run({name: frame for name, frame in frames.items()})
    for name, frame in extra.items():
        if not frame.empty and "run_id" not in frame.columns:
            frame.insert(0, "run_id", run_id)
    store.export_csv(run_id, folder, extra=extra)
    report(len(tasks), f"Saved run {run_id}.")
    return run_id


def rescore_scenario(run_id: str, variable: str, percent: int, mode: str, repeat: int, decisions: dict[int, str]) -> None:
    """Recompute one repeat after review decisions and store it beside the automatic rows."""
    loaded = load_heart_data()
    state = build_state(loaded.frame, [int(repeat)])
    result = run_repeat(state, variable, int(percent), mode, int(repeat), decisions=decisions, source="reviewed")
    store = StudyStore()
    keys = (run_id, variable, int(percent), mode, int(repeat))
    replace = "DELETE FROM {table} WHERE run_id=? AND variable=? AND percent=? AND mode=? AND repeat=? AND source='reviewed'"
    for name in ("model_scores", "coefficients", "importances", "detection_scores", "variable_stats", "correlations"):
        frame = pd.DataFrame(result[name])
        if frame.empty:
            continue
        frame.insert(0, "run_id", run_id)
        store.write_frame(name, frame, replace_sql=replace.format(table=name), replace_params=keys)
    manual = pd.DataFrame(result["change_log"])
    if not manual.empty:
        manual = manual.loc[manual["action"].astype(str).str.startswith("review_")]
        if not manual.empty:
            manual.insert(0, "run_id", run_id)
            store.write_frame("change_log", manual)
    decision_rows = []
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    logged = {int(row["row_id"]): row for row in result["change_log"] if str(row["action"]).startswith("review_")}
    for row_id, decision in decisions.items():
        logged_row = logged.get(int(row_id), {})
        decision_rows.append(
            {
                "run_id": run_id,
                "variable": variable,
                "percent": int(percent),
                "mode": mode,
                "repeat": int(repeat),
                "row_id": int(row_id),
                "decision": decision,
                "old_value": logged_row.get("old_value", np.nan),
                "new_value": logged_row.get("new_value", np.nan),
                "created_at": created_at,
            }
        )
    if decision_rows:
        store.write_frame(
            "review_decisions",
            pd.DataFrame(decision_rows),
            replace_sql="DELETE FROM review_decisions WHERE run_id=? AND variable=? AND percent=? AND mode=? AND repeat=?",
            replace_params=keys,
        )
    folder = RESULTS_DIR / run_id
    if folder.exists():
        frames = {name: store.read_table(name, run_id) for name in ("model_scores", "detection_scores")}
        extra = summarise_run(frames)
        for name, frame in extra.items():
            if not frame.empty and "run_id" not in frame.columns:
                frame.insert(0, "run_id", run_id)
            frame.to_csv(folder / f"{name}.csv", index=False)
        store.read_table("change_log", run_id).to_csv(folder / "change_log.csv", index=False)
        store.read_table("review_decisions", run_id).to_csv(folder / "review_decisions.csv", index=False)
        for name in ("model_scores", "coefficients", "importances", "detection_scores", "variable_stats", "correlations"):
            store.read_table(name, run_id).to_csv(folder / f"{name}.csv", index=False)
