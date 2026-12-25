"""Streamlit interface for the heart-disease unit-inconsistency study."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from heart_units.constants import (
    MODEL_LABELS,
    MODEL_NAMES,
    PERCENTS,
    SETTING_LABELS,
    SETTINGS,
    VARIABLES,
)
from heart_units.data import RESULTS_DIR, load_heart_data, load_uploads
from heart_units.notes import build_notes
from heart_units.pipeline import rescore_scenario, run_all
from heart_units.stats import paired_comparisons, prefer_reviewed, summarise_values
from heart_units.storage import StudyStore
from heart_units.stress import RULE_DOUBLE, RULE_EXISTING

st.set_page_config(page_title="Unit inconsistency study", layout="wide")

MODE_OPTIONS = {"random-row": "random_row", "whole-site": "whole_site"}
MODE_LABEL = {value: key for key, value in MODE_OPTIONS.items()}
CLEAN = "#1b7f4e"
CORRUPT = "#b33a3a"
FIXED = "#1f4e79"
SETTING_COLOR = {
    "clean_clean": CLEAN,
    "corrupted_corrupted": CORRUPT,
    "fixed_fixed": FIXED,
    "corrupted_train_clean_test": "#e07a3d",
    "clean_train_corrupted_test": "#8c4a4a",
    "fixed_train_clean_test": "#4c78a8",
    "clean_train_fixed_test": "#72b7b2",
}


def fmt(value, digits=3):
    if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return frame
    out = frame.copy()
    for column in ("percent", "repeat", "row_id"):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype("Int64")
    return out


@st.cache_data(show_spinner=False)
def ground_truth():
    loaded = load_heart_data()
    return loaded.frame, loaded.audit, loaded.missingness, loaded.site_summary, loaded.source


@st.cache_data(show_spinner=False)
def stored_table(run_id: str, name: str, token: int) -> pd.DataFrame:
    del token
    return normalize(StudyStore().read_table(name, run_id))


@st.cache_data(show_spinner=False)
def stored_runs(token: int) -> pd.DataFrame:
    del token
    return StudyStore().list_runs()


def token() -> int:
    return int(st.session_state.get("cache_token", 0))


def bump() -> None:
    st.session_state["cache_token"] = token() + 1
    st.cache_data.clear()


def latest_run_id() -> str | None:
    runs = stored_runs(token())
    if runs.empty:
        return None
    return str(runs.iloc[0]["run_id"])


def active_run_id() -> str | None:
    if st.session_state.get("run_id"):
        return str(st.session_state["run_id"])
    found = latest_run_id()
    if found:
        st.session_state["run_id"] = found
    return found


def slice_rows(frame: pd.DataFrame, variable: str, percent: int, mode: str, repeat: int | None = None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return frame
    out = frame[(frame["variable"] == variable) & (frame["percent"] == int(percent)) & (frame["mode"] == mode)]
    if repeat is not None and "repeat" in out.columns:
        out = out[out["repeat"] == int(repeat)]
    return out


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def offer(frame: pd.DataFrame, filename: str, label: str) -> None:
    st.download_button(label, csv_bytes(frame), file_name=filename, mime="text/csv", key=f"dl-{filename}-{token()}")


def mean_table(frame: pd.DataFrame, group: list[str], values: list[str]) -> pd.DataFrame:
    present = [column for column in values if column in frame.columns]
    if frame is None or frame.empty or not present:
        return pd.DataFrame()
    return summarise_values(frame, group, present)


def chart_layout(fig, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=420,
        legend_title_text="",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def bar_conditions(stats: pd.DataFrame, value: str, title: str, ylab: str) -> go.Figure | None:
    if stats.empty or f"{value}_mean" not in stats.columns and value not in stats.columns:
        return None
    if f"{value}_mean" in stats.columns:
        y = stats[f"{value}_mean"]
        low = stats[f"{value}_low"] if f"{value}_low" in stats.columns else None
        high = stats[f"{value}_high"] if f"{value}_high" in stats.columns else None
    else:
        y = stats[value]
        low = high = None
    colors = {"clean": CLEAN, "corrupted": CORRUPT, "fixed": FIXED}
    fig = go.Figure()
    error = None
    if low is not None and high is not None and low.notna().any():
        error = dict(type="data", symmetric=False, array=(high - y).fillna(0), arrayminus=(y - low).fillna(0))
    fig.add_trace(
        go.Bar(
            x=stats["condition"],
            y=y,
            error_y=error,
            marker_color=[colors.get(str(item), "#888") for item in stats["condition"]],
        )
    )
    fig.update_yaxes(title=ylab)
    return chart_layout(fig, title)


def line_by_percent(summary: pd.DataFrame, model: str, metric: str) -> go.Figure | None:
    if summary.empty:
        return None
    fig = go.Figure()
    part = summary[summary["model"] == model]
    for setting in SETTINGS:
        rows = part[part["setting"] == setting].sort_values("percent")
        column = f"{metric}_mean"
        if rows.empty or column not in rows.columns:
            continue
        y = rows[column]
        low = rows[f"{metric}_low"]
        high = rows[f"{metric}_high"]
        fig.add_trace(
            go.Scatter(
                x=rows["percent"],
                y=y,
                mode="lines+markers",
                name=SETTING_LABELS[setting],
                line=dict(color=SETTING_COLOR[setting]),
                error_y=dict(type="data", symmetric=False, array=(high - y).fillna(0), arrayminus=(y - low).fillna(0)),
            )
        )
    fig.update_xaxes(title="Requested percent converted")
    fig.update_yaxes(title=metric)
    return chart_layout(fig, f"{MODEL_LABELS[model]} across error fractions")


def overview(audit: pd.DataFrame, run_id: str | None) -> None:
    st.header("Overview")
    st.markdown(
        """
This study asks what happens when the same clinical measurement is stored in different units
and nobody notices. The UCI Heart Disease processed cohorts are the ground truth.
Cholesterol is then divided by **38.67** (mg/dL recorded as mmol/L) or resting blood pressure
is multiplied by **0.133322** (mmHg recorded as kPa). A synthetic weight column, in kilograms,
is multiplied by **2.20462** so the same checks can be shown where kilograms and pounds overlap.

The target is `num > 0`. Slope, `ca`, `thal`, and the site label are not used as predictors.
The sidebar chooses which saved result to show. **Run all** fits every variable, fraction, mode, and model.
        """
    )
    st.subheader("What one run does")
    st.markdown(
        """
1. Load the four cohorts, treat `?` and cholesterol 0 as missing, and audit problems already in the files.
2. Inject the unit error at 0, 1, 5, 10, 25, and 50 percent, either in random rows or in whole sites. Each setting is repeated for 30 seeds.
3. Detect the error from the recorded label, plausible ranges, training-set site medians, and a two-component mixture on the log values. The detector does not receive the list of corrupted rows.
4. Convert a value only when it can belong to the alternate unit and not the recorded unit. Ambiguous values stay in the review queue, with the old value, suggested value, rule, and reason.
5. Compare means, variances, correlations, Welch tests, and Cohen's d on the clean, corrupted, and fixed columns. For random rows, compare those moments with `mean(1-p+pc)` and `E[x^2](1-p+pc^2)`.
6. Fit a majority-class baseline, logistic regression, k-nearest neighbours, and a random forest. Score ROC-AUC, F1, and accuracy on matched data and on the two mismatched directions: corrupted train with clean test, and clean train with corrupted test.
7. Run four stress scenarios on the same splits. Training rows stay clean. The whole test set is left clean, converted to mmol/L and kPa, or converted a second time. The existing detector runs first. A range rule for that second conversion is then added, and both repairs are scored.
8. Save the run to SQLite and to `results/<run_id>/`.
        """
    )
    if run_id:
        st.success(f"Showing saved run {run_id}.")
        runtime = stored_table(run_id, "runtimes", token())
        if not runtime.empty:
            headline = runtime.loc[~runtime["stage"].astype(str).str.startswith("scenario"), ["stage", "seconds", "detail"]]
            st.subheader("Runtime")
            st.caption("Load, compute, and save are wall-clock times. Inject, detect, convert, statistics, and models are the sum of worker time across scenarios, so they can add up to more than the compute wall clock.")
            st.dataframe(headline, width="stretch", hide_index=True)
            offer(headline, f"{run_id}_runtime.csv", "Download runtime")
    else:
        st.info("No saved run yet. Use Run all in the sidebar. The data tab already shows the unmodified files.")
    st.subheader("Problems already in the source files")
    st.caption("These checks describe the files before any unit error is injected.")
    st.dataframe(audit, width="stretch", hide_index=True)
    offer(audit, "ground_truth_audit.csv", "Download audit")


def data_analysis(frame: pd.DataFrame, summary: pd.DataFrame, missing: pd.DataFrame, variable: str) -> None:
    st.header("Data analysis")
    spec = VARIABLES[variable]
    st.caption(
        "These charts use the unmodified measurements, including the synthetic weight column. "
        f"{spec.label} is recorded in {spec.original_unit}. {spec.description}"
    )
    counts = frame.groupby("site").size().rename("rows").reset_index()
    disease = frame.groupby("site")["disease"].mean().rename("disease_rate").reset_index()
    st.dataframe(counts.merge(disease, on="site"), width="stretch", hide_index=True)

    chosen = summary[(summary["variable"] == variable)].copy()
    st.subheader(f"Summary by site: {spec.label}")
    st.dataframe(chosen, width="stretch", hide_index=True)
    offer(chosen, f"summary_{variable}.csv", "Download this summary")
    with st.expander("Summary for every variable"):
        st.dataframe(summary, width="stretch", hide_index=True)
        offer(summary, "site_summary.csv", "Download full summary")

    st.subheader("Missing values")
    st.dataframe(missing, width="stretch", hide_index=True)
    heat = missing.pivot(index="variable", columns="site", values="pct_missing")
    heat_fig = px.imshow(
        heat,
        text_auto=".0f",
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels=dict(color="% missing"),
        title="Percent missing by site and variable",
    )
    heat_fig.update_layout(template="plotly_white", height=520)
    st.plotly_chart(heat_fig, width="stretch")
    st.caption("Cholesterol recorded as 0 is counted as missing. Switzerland has no usable cholesterol values after that rule. Question marks in the files are missing as well.")

    values = frame[["site", variable]].dropna()
    values = values[np.isfinite(values[variable].to_numpy(dtype=float))]
    empty_sites = sorted(set(frame["site"]) - set(values["site"]))
    st.subheader(f"Distribution of {spec.label}")
    if values.empty:
        st.warning("This variable has no positive numeric values to plot.")
        return
    if empty_sites:
        st.caption("No values to plot for: " + ", ".join(empty_sites) + ".")
    histogram = px.histogram(
        values,
        x=variable,
        facet_col="site",
        color="site",
        title=f"{spec.label} ({spec.original_unit}) by site",
    )
    histogram.update_layout(template="plotly_white", height=420, showlegend=False)
    st.plotly_chart(histogram, width="stretch")
    box = px.box(values, x="site", y=variable, color="site", title=f"{spec.label} by site")
    box.update_layout(template="plotly_white", height=420, showlegend=False)
    box.update_yaxes(title=spec.original_unit)
    st.plotly_chart(box, width="stretch")
    st.caption("Each box shows the median, quartiles, and points beyond the usual whiskers. A site with no values is omitted rather than drawn as zero.")


def detection_tab(run_id: str, variable: str, percent: int, mode: str, repeat: int | None) -> None:
    st.header("Detection and review")
    spec = VARIABLES[variable]
    detection = prefer_reviewed(stored_table(run_id, "detection_scores", token()))
    meta = stored_table(run_id, "metadata_checks", token())
    scenarios = stored_table(run_id, "scenarios", token())
    held = slice_rows(detection, variable, percent, mode)
    held = held[held["split"] == "test"] if not held.empty and "split" in held.columns else held
    summary = mean_table(
        held,
        ["variable", "percent", "mode"],
        ["precision", "recall", "fpr", "false_alarms", "auto_recall", "post_fix_residual_rate", "post_fix_false_change_rate", "n_ambiguous_range"],
    )
    scenario_rows = slice_rows(scenarios, variable, percent, mode, repeat)
    realized = np.nan
    sites_text = ""
    if not scenario_rows.empty:
        realized = float(scenario_rows["realized_fraction"].mean() * 100.0)
        sites_text = ", ".join(sorted({item for item in scenario_rows["sites"].fillna("") if item})) or "none"
    row = summary.iloc[0].to_dict() if not summary.empty else {}
    notes = build_notes(
        {
            "variable_label": spec.label,
            "original_unit": spec.original_unit,
            "alternate_unit": spec.alternate_unit,
            "factor": spec.factor,
            "percent": percent,
            "mode": mode,
            "realized_percent": realized,
            "sites_text": sites_text,
            "synthetic": spec.synthetic,
            "precision": row.get("precision_mean"),
            "recall": row.get("recall_mean"),
            "false_alarms": row.get("false_alarms_mean"),
            "residual_rate": row.get("post_fix_residual_rate_mean"),
            "false_change_rate": row.get("post_fix_false_change_rate_mean"),
            "n_ambiguous": row.get("n_ambiguous_range_mean"),
            "auto_recall": row.get("auto_recall_mean"),
        }
    )
    for note in notes:
        st.write(note)

    st.subheader("Metadata check")
    st.caption("The same corrupted column is checked three times: the recorded unit, a missing label, and the alternate unit as a wrong label.")
    meta_rows = slice_rows(meta, variable, percent, mode, repeat)
    if repeat is None and not meta_rows.empty:
        alarm_rate = (
            meta_rows.groupby("label_case", as_index=False)
            .agg(alarm_rate=("alarm", "mean"), value_conflict_rate=("value_conflict", "mean"), example_status=("status", "first"))
        )
        st.dataframe(alarm_rate, width="stretch", hide_index=True)
    elif not meta_rows.empty:
        st.dataframe(
            meta_rows[["label_case", "declared_unit", "label_status", "status", "alarm", "value_conflict", "fraction_outside_declared", "reason"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("This run has no metadata rows for the current selection.")

    st.subheader("Held-out detection")
    st.caption("Precision, recall, and false alarms are scored on the test rows. The corruption mask is used only for this score, after detection has finished. Intervals are 95% t intervals across seeds.")
    by_percent = mean_table(
        detection[(detection["variable"] == variable) & (detection["mode"] == mode) & (detection["split"] == "test")],
        ["percent"],
        ["precision", "recall", "fpr", "false_alarms", "auto_recall", "post_fix_residual_rate", "post_fix_false_change_rate"],
    )
    if not by_percent.empty:
        st.dataframe(by_percent, width="stretch", hide_index=True)
        offer(by_percent, f"{run_id}_{variable}_{mode}_detection.csv", "Download detection summary")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=by_percent["percent"], y=by_percent["precision_mean"], mode="lines+markers", name="Precision"))
        fig.add_trace(go.Scatter(x=by_percent["percent"], y=by_percent["recall_mean"], mode="lines+markers", name="Recall"))
        fig.add_trace(go.Scatter(x=by_percent["percent"], y=by_percent["auto_recall_mean"], mode="lines+markers", name="Automatic-conversion recall"))
        st.plotly_chart(chart_layout(fig, f"{spec.label}, {MODE_LABEL.get(mode, mode)}"), width="stretch")
        st.caption("Recall counts every flagged row. Automatic-conversion recall counts only rows that were safe to convert without a reviewer. At 0% there are no injected errors, so recall is undefined and false alarms are the whole result.")

    st.subheader("Review queue")
    if repeat is None:
        st.info("Choose one seed in the sidebar to approve, reject, or convert individual rows.")
        return
    log = slice_rows(stored_table(run_id, "change_log", token()), variable, percent, mode, repeat)
    queue = log[log["action"] == "review"].copy() if not log.empty and "action" in log.columns else pd.DataFrame()
    auto = log[log["action"] == "auto"].copy() if not log.empty and "action" in log.columns else pd.DataFrame()
    st.write(f"Automatic conversions in this seed: {len(auto)}. Queued rows: {len(queue)}.")
    if not auto.empty:
        with st.expander("Automatic change log"):
            show_cols = [column for column in ("row_id", "site", "split", "old_value", "new_value", "rule", "reason") if column in auto.columns]
            st.dataframe(auto[show_cols].head(100), width="stretch", hide_index=True)
            offer(auto, f"{run_id}_auto_{variable}_{percent}_{mode}_{repeat}.csv", "Download automatic changes")
    if queue.empty:
        st.success("Nothing is waiting for review at this selection.")
        return
    decisions_frame = slice_rows(stored_table(run_id, "review_decisions", token()), variable, percent, mode, repeat)
    existing = {}
    if not decisions_frame.empty:
        existing = {int(row.row_id): row.decision for row in decisions_frame.itertuples(index=False)}
    queue["decision"] = [existing.get(int(row_id), "pending") for row_id in queue["row_id"]]
    st.caption("Approve converts a row only when the detector suggested a value. Reject keeps the stored value. Convert always divides by the pre-specified factor. Original value is the file measurement and was not given to the detector. Applying a new set replaces the previous review for this seed.")
    editor = queue.head(150).copy()
    show = [column for column in ("row_id", "site", "split", "old_value", "suggested_value", "original_value", "rule", "reason", "decision") if column in editor.columns]
    edited = st.data_editor(
        editor[show],
        column_config={"decision": st.column_config.SelectboxColumn("decision", options=["pending", "approve", "reject", "convert"], required=True)},
        disabled=[column for column in show if column != "decision"],
        hide_index=True,
        width="stretch",
        key=f"queue-{run_id}-{variable}-{percent}-{mode}-{repeat}-{token()}",
    )
    if len(queue) > 150:
        st.caption(f"The editor shows 150 of {len(queue)} queued rows. Decisions already stored for the other rows are kept unless you use a bulk action.")
    left, middle, right = st.columns(3)
    if left.button("Apply these decisions and recompute", type="primary"):
        merged = dict(existing)
        for row in edited.itertuples(index=False):
            choice = str(row.decision)
            if choice == "pending":
                merged.pop(int(row.row_id), None)
            else:
                merged[int(row.row_id)] = choice
        _recompute(run_id, variable, percent, mode, repeat, merged)
    if middle.button("Convert all queued rows"):
        _recompute(run_id, variable, percent, mode, repeat, {int(row_id): "convert" for row_id in queue["row_id"]})
    if right.button("Reject all queued rows"):
        _recompute(run_id, variable, percent, mode, repeat, {int(row_id): "reject" for row_id in queue["row_id"]})


def _recompute(run_id: str, variable: str, percent: int, mode: str, repeat: int, decisions: dict[int, str]) -> None:
    if not decisions:
        st.warning("There is no decision to apply.")
        return
    with st.spinner("Recomputing this seed after the review decisions."):
        rescore_scenario(run_id, variable, int(percent), mode, int(repeat), decisions)
    bump()
    st.rerun()


STRESS_VERSIONS = (
    ("before_repair", "none", "Before repair"),
    ("after_repair", RULE_EXISTING, "After existing detector"),
    ("after_repair", RULE_DOUBLE, "After double-conversion rule"),
)
STRESS_COLORS = {
    "Before repair": CORRUPT,
    "After existing detector": "#e07a3d",
    "After double-conversion rule": FIXED,
    "Clean test": CLEAN,
}


def stress_section(run_id: str) -> None:
    st.subheader("Stress scenarios")
    st.caption(
        "Training rows stay in the recorded units. Each scenario then changes the whole test set. "
        "Clean is the unmodified test set. The new source divides cholesterol by 38.67 and multiplies blood pressure by 0.133322. "
        "The wrong conversions multiply cholesterol by 38.67 and, in the last scenario, divide blood pressure by 0.133322. "
        "Those wrong conversions are simulated. The detector is scored on the test rows. "
        "Recall, false alarms, and rows sent to review come from the existing rules first. "
        "The double-conversion rule is the same ranges: a value outside both ranges is repaired when multiplying by the pre-specified factor lands inside the recorded-unit range."
    )
    detection = stored_table(run_id, "stress_detection", token())
    scores = stored_table(run_id, "stress_scores", token())
    if (detection is None or detection.empty) and (scores is None or scores.empty):
        st.info("This saved run has no stress scenarios. Run all again to add them. Older runs still open.")
        return
    if not detection.empty:
        detection = detection.sort_values(["scenario_order", "rule", "variable", "repeat"])
        summary = mean_table(
            detection,
            ["scenario_order", "scenario_label", "rule", "variable"],
            ["recall", "false_alarms", "n_review", "n_auto", "n_inverse_rule", "post_fix_residual_rate", "post_fix_false_change_rate"],
        )
        summary["_rule"] = summary["rule"].map({RULE_EXISTING: 0, RULE_DOUBLE: 1}).fillna(2)
        summary = summary.sort_values(["scenario_order", "_rule", "variable"]).drop(columns="_rule")
        shown = summary.drop(columns=["scenario_order"])
        st.markdown("**Detection and repair**")
        st.dataframe(shown, width="stretch", hide_index=True)
        offer(detection, f"{run_id}_stress_detection.csv", "Download stress detection")
        st.caption(
            "Recall and false alarms use the test rows. A corrupted row that is only queued does not count as detected. "
            "Rows sent to review are test rows with a review action. "
            "The residual rate is the share of corrupted test values that automatic repair did not restore. "
            "Existing is the detector without the double-conversion rule."
        )
        recall_fig = go.Figure()
        for rule, label, color in (
            (RULE_EXISTING, "Existing detector", CORRUPT),
            (RULE_DOUBLE, "With double-conversion rule", FIXED),
        ):
            part = summary[summary["rule"] == rule]
            if part.empty or "recall_mean" not in part.columns:
                continue
            recall_fig.add_trace(
                go.Bar(
                    x=part["scenario_label"] + " / " + part["variable"],
                    y=part["recall_mean"],
                    name=label,
                    marker_color=color,
                )
            )
        if recall_fig.data:
            recall_fig.update_layout(barmode="group")
            st.plotly_chart(chart_layout(recall_fig, "Test-set recall before and after the double-conversion rule"), width="stretch")
            st.caption("A bar at zero means the detector flagged none of the converted test values. Queued rows are in the table, not in this recall.")
    if scores.empty:
        return
    scores = scores.sort_values(["scenario_order", "stage", "rule", "model", "repeat"])
    pieces = []
    clean = scores[scores["stage"] == "clean"]
    if not clean.empty:
        clean_summary = mean_table(clean, ["scenario_label", "model"], ["roc_auc", "f1", "accuracy"])
        clean_summary["version"] = "Clean test"
        clean_summary["scenario_order"] = 0
        pieces.append(clean_summary)
    for stage, rule, label in STRESS_VERSIONS:
        part = scores[(scores["stage"] == stage) & (scores["rule"] == rule)]
        if part.empty:
            continue
        summary = mean_table(part, ["scenario_order", "scenario_label", "model"], ["roc_auc", "f1", "accuracy"])
        summary["version"] = label
        pieces.append(summary)
    if not pieces:
        return
    combined = pd.concat(pieces, ignore_index=True)
    order = {"Clean test": 0, "Before repair": 1, "After existing detector": 2, "After double-conversion rule": 3}
    model_order = {name: index for index, name in enumerate(MODEL_NAMES)}
    combined["version_order"] = combined["version"].map(order)
    combined["model_order"] = combined["model"].map(model_order)
    combined = combined.sort_values(["scenario_order", "model_order", "version_order"])
    st.markdown("**Scores before and after repair**")
    st.dataframe(combined.drop(columns=["scenario_order", "version_order", "model_order"]), width="stretch", hide_index=True)
    offer(scores, f"{run_id}_stress_scores.csv", "Download stress scores")
    st.caption(
        "Models are trained on the clean training rows and scored on the test rows. "
        "Before repair is the converted test set. The two repair rows use automatic conversion only. "
        "Intervals are 95% t intervals across the 30 seeds. The majority class does not use the measurements."
    )
    chart = combined[combined["version"] != "Clean test"].copy()
    if chart.empty or "roc_auc_mean" not in chart.columns:
        return
    fig = go.Figure()
    for label in ("Before repair", "After existing detector", "After double-conversion rule"):
        part = chart[chart["version"] == label]
        if part.empty:
            continue
        y = part["roc_auc_mean"]
        error = None
        if "roc_auc_low" in part.columns and part["roc_auc_low"].notna().any():
            error = dict(
                type="data",
                symmetric=False,
                array=(part["roc_auc_high"] - y).fillna(0),
                arrayminus=(y - part["roc_auc_low"]).fillna(0),
            )
        fig.add_trace(
            go.Bar(
                x=part["scenario_label"] + " / " + part["model"].map(MODEL_LABELS),
                y=y,
                name=label,
                marker_color=STRESS_COLORS[label],
                error_y=error,
            )
        )
    fig.update_layout(barmode="group")
    st.plotly_chart(chart_layout(fig, "ROC-AUC on the stress scenarios"), width="stretch")
    st.caption("Each group is one scenario and one model. The error bars are 95% t intervals across seeds.")


def comparison_tab(run_id: str, variable: str, percent: int, mode: str, model: str, repeat: int | None) -> None:
    st.header("Comparison")
    stress_section(run_id)
    spec = VARIABLES[variable]
    stats = prefer_reviewed(stored_table(run_id, "variable_stats", token()))
    theory = stored_table(run_id, "theory", token())
    scores = prefer_reviewed(stored_table(run_id, "model_scores", token()))
    correlations = prefer_reviewed(stored_table(run_id, "correlations", token()))
    importances = prefer_reviewed(stored_table(run_id, "importances", token()))
    coefficients = prefer_reviewed(stored_table(run_id, "coefficients", token()))
    scenarios = stored_table(run_id, "scenarios", token())
    detection = prefer_reviewed(stored_table(run_id, "detection_scores", token()))

    stat_rows = slice_rows(stats, variable, percent, mode, repeat)
    if repeat is None:
        stat_view = mean_table(stat_rows, ["condition"], ["mean", "population_variance", "sample_variance", "welch_t", "welch_p", "cohens_d"])
    else:
        stat_view = stat_rows
    theory_rows = slice_rows(theory, variable, percent, mode, repeat)
    scenario_rows = slice_rows(scenarios, variable, percent, mode, repeat)
    held = slice_rows(detection, variable, percent, mode)
    held = held[held["split"] == "test"] if not held.empty else held
    if repeat is not None and not held.empty:
        held = held[held["repeat"] == int(repeat)]
    detection_view = mean_table(held, ["variable"], ["precision", "recall", "false_alarms", "post_fix_residual_rate", "post_fix_false_change_rate", "auto_recall", "n_ambiguous_range"])

    def pulled(frame, column):
        if frame is None or frame.empty or column not in frame.columns:
            return np.nan
        if f"{column}_mean" in frame.columns:
            return frame.iloc[0][f"{column}_mean"]
        return frame.iloc[0][column]

    mean_by = {}
    d_by = {}
    if not stat_view.empty and "condition" in stat_view.columns:
        for _, item in stat_view.iterrows():
            mean_by[item["condition"]] = item["mean_mean"] if "mean_mean" in stat_view.columns else item["mean"]
            d_by[item["condition"]] = item["cohens_d_mean"] if "cohens_d_mean" in stat_view.columns else item["cohens_d"]
    det_row = detection_view.iloc[0].to_dict() if not detection_view.empty else {}
    paired = paired_comparisons(slice_rows(scores, variable, percent, mode))
    paired = paired[(paired["model"] == model) & (paired["metric"] == "roc_auc")] if not paired.empty else paired
    paired_notes = []
    if repeat is None and not paired.empty:
        for _, item in paired.iterrows():
            if item["setting"] in {"corrupted_corrupted", "fixed_fixed", "corrupted_train_clean_test", "clean_train_corrupted_test"}:
                paired_notes.append(item.to_dict())
    realized = float(scenario_rows["realized_fraction"].mean() * 100.0) if not scenario_rows.empty else np.nan
    sites_text = ", ".join(sorted({item for item in scenario_rows["sites"].fillna("") if item})) if not scenario_rows.empty else ""
    theory_mean = theory_rows["mean_theory"].mean() if not theory_rows.empty else np.nan
    gap_mean = theory_rows["mean_gap"].mean() if not theory_rows.empty else np.nan
    p_mean = theory_rows["p"].mean() if not theory_rows.empty else np.nan
    for note in build_notes(
        {
            "variable_label": spec.label,
            "original_unit": spec.original_unit,
            "alternate_unit": spec.alternate_unit,
            "factor": spec.factor,
            "percent": percent,
            "mode": mode,
            "realized_percent": realized,
            "sites_text": sites_text or "none",
            "mean_clean": mean_by.get("clean"),
            "mean_corrupted": mean_by.get("corrupted"),
            "mean_fixed": mean_by.get("fixed"),
            "mean_theory": theory_mean,
            "mean_gap": gap_mean,
            "p": p_mean,
            "cohens_d_clean": d_by.get("clean"),
            "cohens_d_corrupted": d_by.get("corrupted"),
            "model_label": MODEL_LABELS[model],
            "paired": paired_notes,
            "precision": det_row.get("precision_mean", det_row.get("precision")),
            "recall": det_row.get("recall_mean", det_row.get("recall")),
            "false_alarms": det_row.get("false_alarms_mean", det_row.get("false_alarms")),
            "residual_rate": det_row.get("post_fix_residual_rate_mean", det_row.get("post_fix_residual_rate")),
            "false_change_rate": det_row.get("post_fix_false_change_rate_mean", det_row.get("post_fix_false_change_rate")),
            "synthetic": spec.synthetic,
            "auto_recall": det_row.get("auto_recall_mean", det_row.get("auto_recall")),
            "n_ambiguous": det_row.get("n_ambiguous_range_mean", det_row.get("n_ambiguous_range")),
        }
    ):
        st.write(note)

    st.subheader("Mean, variance, and the disease contrast")
    if stat_view.empty:
        st.info("No statistics are stored for this selection.")
    else:
        order = {"clean": 0, "corrupted": 1, "fixed": 2}
        stat_view = stat_view.copy()
        stat_view["_order"] = stat_view["condition"].map(order)
        stat_view = stat_view.sort_values("_order").drop(columns="_order")
        st.dataframe(stat_view, width="stretch", hide_index=True)
        offer(stat_view, f"{run_id}_{variable}_{percent}_{mode}_stats.csv", "Download statistics")
        figure = bar_conditions(stat_view, "mean", f"Mean of {spec.label}", spec.original_unit)
        if figure is not None:
            st.plotly_chart(figure, width="stretch")
            st.caption("Green is the original column, red is the column after the unit error, and blue is the column after automatic conversion. Error bars, when shown, are 95% t intervals across the 30 seeds.")
        variance = bar_conditions(stat_view, "population_variance", f"Population variance of {spec.label}", "population variance")
        if variance is not None:
            st.plotly_chart(variance, width="stretch")
            st.caption("Population variance is E[x^2] - (E[x])^2, which is the variance in the conversion formula. The table also lists the usual sample variance.")

    st.subheader("Formula against the observed moments")
    if theory_rows.empty:
        st.info("No moment comparison is stored for this selection.")
    else:
        if repeat is None:
            theory_view = mean_table(
                theory_rows,
                ["formula_applies"],
                ["p", "mean_clean", "mean_observed", "mean_theory", "mean_gap", "second_observed", "second_theory", "second_gap", "variance_observed", "variance_theory", "algebra_gap"],
            )
        else:
            theory_view = theory_rows
        st.dataframe(theory_view, width="stretch", hide_index=True)
        offer(theory_rows, f"{run_id}_{variable}_{percent}_{mode}_theory.csv", "Download moment comparison")
        if mode == "random_row":
            st.caption("For a random subset, the expected mean is mean(1 - p + pc) and the expected second moment is E[x^2](1 - p + pc^2). p is the realized fraction of positive values. The algebra gap checks that the chosen rows were multiplied by c; it should be about zero.")
        else:
            st.caption("Whole sites are converted together, so this random-row expectation is only a contrast. The algebra gap should still be about zero because every chosen row is multiplied by c.")

    st.subheader("Correlations")
    corr_rows = slice_rows(correlations, variable, percent, mode, repeat)
    if corr_rows.empty:
        st.info("No correlations are stored for this selection.")
    else:
        if repeat is None:
            corr_view = mean_table(corr_rows, ["condition", "other"], ["pearson_r"])
            corr_view = corr_view.rename(columns={"pearson_r_mean": "pearson_r"})
        else:
            corr_view = corr_rows
        focus = corr_view[corr_view["other"].isin(["age", "thalach", "oldpeak", "disease", "trestbps", "chol", "weight_kg"])]
        st.dataframe(focus, width="stretch", hide_index=True)
        if not focus.empty:
            corr_fig = px.bar(
                focus,
                x="other",
                y="pearson_r",
                color="condition",
                barmode="group",
                color_discrete_map={"clean": CLEAN, "corrupted": CORRUPT, "fixed": FIXED},
                title=f"Pearson correlation with {spec.label}",
            )
            corr_fig.update_layout(template="plotly_white", height=420)
            st.plotly_chart(corr_fig, width="stretch")
            st.caption("Disease is coded 0 or 1, so its correlation is a point-biserial correlation. Chest-pain type and resting ECG are not plotted here because their numeric codes are categories.")

    st.subheader("Models")
    score_rows = slice_rows(scores, variable, percent, mode)
    if score_rows.empty:
        st.info("No model scores are stored for this selection.")
        return
    if repeat is None:
        score_view = mean_table(score_rows, ["model", "setting"], ["roc_auc", "f1", "accuracy"])
        chosen = score_view[score_view["model"] == model]
    else:
        chosen = score_rows[(score_rows["model"] == model) & (score_rows["repeat"] == int(repeat))]
    if not chosen.empty:
        chosen = chosen.copy()
        chosen["setting_label"] = chosen["setting"].map(SETTING_LABELS)
        st.dataframe(chosen, width="stretch", hide_index=True)
        offer(chosen, f"{run_id}_{variable}_{percent}_{mode}_{model}_scores.csv", "Download these scores")
        metric_name = "roc_auc_mean" if "roc_auc_mean" in chosen.columns else "roc_auc"
        order = [setting for setting in SETTINGS if setting in set(chosen["setting"])]
        ordered = chosen.set_index("setting").loc[order].reset_index()
        fig = go.Figure(go.Bar(x=ordered["setting"].map(SETTING_LABELS), y=ordered[metric_name], marker_color=[SETTING_COLOR[item] for item in ordered["setting"]]))
        if "roc_auc_low" in ordered.columns:
            fig.update_traces(error_y=dict(type="data", symmetric=False, array=(ordered["roc_auc_high"] - ordered["roc_auc_mean"]).fillna(0), arrayminus=(ordered["roc_auc_mean"] - ordered["roc_auc_low"]).fillna(0)))
        st.plotly_chart(chart_layout(fig, f"{MODEL_LABELS[model]} ROC-AUC"), width="stretch")
        st.caption("Clean/clean is the unmodified split. Corrupted/corrupted and fixed/fixed use the same version on both sides. The two mismatched bars train on one version and test on the other. Error bars are 95% t intervals across seeds.")
    across = mean_table(scores[(scores["variable"] == variable) & (scores["mode"] == mode) & (scores["model"] == model)], ["percent", "setting"], ["roc_auc"])
    across["model"] = model
    figure = line_by_percent(across, model, "roc_auc")
    if figure is not None:
        st.plotly_chart(figure, width="stretch")
        st.caption(f"The selected fraction is {percent}%. The lines show how ROC-AUC changes as more values are converted. A lower ROC-AUC means weaker discrimination.")

    if repeat is None and not paired.empty:
        st.subheader("Paired comparison with the clean score")
        st.dataframe(paired, width="stretch", hide_index=True)
        offer(paired, f"{run_id}_{variable}_{percent}_{mode}_{model}_paired.csv", "Download paired comparison")
        st.caption("Each seed contributes one difference: the selected setting minus clean/clean. The mean difference is the size of the change. Cohen's dz divides that mean by the standard deviation of the seed-level differences. The p-value is from a paired t-test.")

    st.subheader("Logistic coefficients and permutation importance")
    coef_rows = slice_rows(coefficients, variable, percent, mode, repeat)
    coef_rows = coef_rows[(coef_rows["model"] == "logistic_regression") & (coef_rows["setting"].isin(["clean_clean", "corrupted_train_clean_test", "fixed_fixed"]))] if not coef_rows.empty else coef_rows
    if model == "logistic_regression" and not coef_rows.empty:
        if repeat is None:
            coef_view = mean_table(coef_rows, ["setting", "feature"], ["coefficient"])
            coef_view = coef_view.rename(columns={"coefficient_mean": "coefficient"})
        else:
            coef_view = coef_rows
        st.dataframe(coef_view, width="stretch", hide_index=True)
        st.caption("Continuous predictors are standardised from the training rows. Coefficients are per standard deviation for those predictors, and per 0/1 step for sex, fasting blood sugar, exercise angina, and the one-hot codes. The reference chest-pain code is typical angina (1). The reference ECG is normal (0).")
    imp_rows = slice_rows(importances, variable, percent, mode, repeat)
    imp_rows = imp_rows[(imp_rows["model"] == model) & (imp_rows["setting"].isin(["clean_clean", "corrupted_corrupted", "fixed_fixed", "corrupted_train_clean_test"]))] if not imp_rows.empty else imp_rows
    if model == "majority":
        st.caption("The majority baseline has no fitted features, so permutation importance is not defined for it.")
    elif imp_rows.empty:
        st.caption("Permutation importance is stored for the matched settings and for corrupted train / clean test.")
    else:
        if repeat is None:
            imp_view = mean_table(imp_rows, ["setting", "feature"], ["importance_mean"])
            y_column = "importance_mean_mean"
        else:
            imp_view = imp_rows
            y_column = "importance_mean"
        imp_fig = px.bar(
            imp_view,
            x="feature",
            y=y_column,
            color="setting",
            barmode="group",
            title=f"Permutation importance, {MODEL_LABELS[model]}",
        )
        imp_fig.update_layout(template="plotly_white", height=460)
        st.plotly_chart(imp_fig, width="stretch")
        st.caption("Importance is the drop in ROC-AUC when a column of the model matrix is shuffled. It uses the test rows and three repeats. A larger bar means the model relied more on that column.")


def history_tab(variable: str, percent: int, mode: str, model: str) -> None:
    st.header("History")
    runs = stored_runs(token())
    if runs.empty:
        st.info("No runs have been saved yet.")
        return
    show = runs[["run_id", "created_at", "n_rows"]].copy()
    st.dataframe(show, width="stretch", hide_index=True)
    st.caption("Each row is one complete press of Run all, or one command-line run. The time is the local time when the run was saved.")
    picked = st.selectbox("Run to open", show["run_id"].tolist(), index=0)
    if st.button("Load this run"):
        st.session_state["run_id"] = picked
        bump()
        st.rerun()

    st.subheader("Download")
    folder = RESULTS_DIR / picked
    tables = [
        "settings",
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
        "review_decisions",
        "audit",
        "site_summary",
        "missingness",
        "runtimes",
        "paired_comparisons",
        "metric_summary",
        "detection_summary",
        "stress_detection",
        "stress_scores",
    ]
    choice = st.selectbox("Table", tables)
    csv_path = folder / f"{choice}.csv"
    if csv_path.exists():
        st.download_button("Download this CSV", csv_path.read_bytes(), file_name=csv_path.name, mime="text/csv", key=f"hist-{picked}-{choice}")
    else:
        frame = stored_table(picked, choice, token())
        if frame.empty:
            st.caption("That table is empty for this run.")
        else:
            offer(frame, f"{picked}_{choice}.csv", "Download this CSV")
    if folder.exists():
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.glob("*")):
                if path.is_file():
                    archive.write(path, arcname=path.name)
        st.download_button("Download the whole run", buffer.getvalue(), file_name=f"{picked}.zip", mime="application/zip", key=f"zip-{picked}")

    st.subheader("Compare two runs")
    if len(show) < 2:
        st.caption("A second saved run is needed before two runs can be compared.")
        return
    left, right = st.columns(2)
    run_a = left.selectbox("First run", show["run_id"].tolist(), index=0, key="cmp-a")
    run_b = right.selectbox("Second run", show["run_id"].tolist(), index=1, key="cmp-b")
    scores_a = slice_rows(prefer_reviewed(stored_table(run_a, "model_scores", token())), variable, percent, mode)
    scores_b = slice_rows(prefer_reviewed(stored_table(run_b, "model_scores", token())), variable, percent, mode)
    if scores_a.empty or scores_b.empty:
        st.warning("One of the runs does not contain this sidebar selection.")
        return
    summary_a = mean_table(scores_a[scores_a["model"] == model], ["setting"], ["roc_auc", "f1", "accuracy"])
    summary_b = mean_table(scores_b[scores_b["model"] == model], ["setting"], ["roc_auc", "f1", "accuracy"])
    merged = summary_a.merge(summary_b, on="setting", suffixes=("_a", "_b"))
    for metric in ("roc_auc", "f1", "accuracy"):
        merged[f"{metric}_difference"] = merged[f"{metric}_mean_b"] - merged[f"{metric}_mean_a"]
    merged["setting_label"] = merged["setting"].map(SETTING_LABELS)
    st.dataframe(merged, width="stretch", hide_index=True)
    st.caption(f"Difference is {run_b} minus {run_a} for {MODEL_LABELS[model]} at {percent}% {MODE_LABEL.get(mode, mode)} {VARIABLES[variable].label}.")
    offer(merged, f"compare_{run_a}_{run_b}.csv", "Download this comparison")


def main() -> None:
    try:
        frame, audit, missing, summary, source = ground_truth()
    except Exception as exc:
        st.error(f"The cohort files could not be loaded: {exc}")
        uploads = st.file_uploader(
            "Upload processed.cleveland.data, processed.hungarian.data, processed.switzerland.data, and processed.va.data",
            accept_multiple_files=True,
        )
        if st.button("Load uploaded files") and uploads:
            try:
                loaded = load_uploads(uploads)
                st.session_state["manual_frame"] = loaded.frame
                st.session_state["manual_audit"] = loaded.audit
                st.session_state["manual_missing"] = loaded.missingness
                st.session_state["manual_summary"] = loaded.site_summary
                st.rerun()
            except Exception as upload_error:
                st.error(str(upload_error))
        st.stop()

    if "manual_frame" in st.session_state:
        frame = st.session_state["manual_frame"]
        audit = st.session_state["manual_audit"]
        missing = st.session_state["manual_missing"]
        summary = st.session_state["manual_summary"]
        source = "upload"

    st.sidebar.title("Display")
    st.sidebar.caption("These controls choose what to display. They do not rerun the study.")
    variable = st.sidebar.selectbox("Variable", list(VARIABLES), format_func=lambda key: VARIABLES[key].label, index=0)
    percent = int(st.sidebar.selectbox("Error fraction (%)", list(PERCENTS), index=list(PERCENTS).index(10)))
    mode_label = st.sidebar.radio("Mode", list(MODE_OPTIONS), index=0)
    mode = MODE_OPTIONS[mode_label]
    model = st.sidebar.selectbox("Model", list(MODEL_NAMES), format_func=lambda key: MODEL_LABELS[key], index=1)
    run_id = active_run_id()
    repeats = list(range(30))
    if run_id:
        scenarios = stored_table(run_id, "scenarios", token())
        if not scenarios.empty:
            repeats = sorted(int(item) for item in scenarios["repeat"].dropna().unique())
    seed_label = st.sidebar.selectbox("Seed", ["All seeds"] + [f"{item} (split seed {20260322 + item})" for item in repeats])
    repeat = None if seed_label == "All seeds" else int(seed_label.split()[0])

    st.sidebar.divider()
    if st.sidebar.button("Run all", type="primary"):
        bar = st.sidebar.progress(0.0)
        message = st.sidebar.empty()

        def report(done: int, total: int, text: str) -> None:
            bar.progress(min(done / total, 1.0) if total else 0.0)
            message.caption(text)

        with st.spinner("Running every variable, fraction, mode, and model, then the stress scenarios."):
            new_id = run_all(progress=report)
        st.session_state["run_id"] = new_id
        bump()
        st.rerun()
    st.sidebar.caption(f"Data source: {source}. Rows: {len(frame)}.")
    with st.sidebar.expander("Upload cohort files"):
        uploads = st.file_uploader("Four processed files", accept_multiple_files=True, key="uploader", label_visibility="collapsed")
        if st.button("Load uploaded files"):
            if not uploads:
                st.warning("Choose the four processed files first.")
            else:
                try:
                    loaded = load_uploads(uploads)
                    st.session_state["manual_frame"] = loaded.frame
                    st.session_state["manual_audit"] = loaded.audit
                    st.session_state["manual_missing"] = loaded.missingness
                    st.session_state["manual_summary"] = loaded.site_summary
                    bump()
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    st.title("Measurement-unit inconsistencies")
    st.caption("UCI Heart Disease, processed Cleveland, Hungarian, Switzerland, and VA cohorts. CC BY 4.0.")
    overview_tab, data_tab, detect_tab, compare_tab, past_tab = st.tabs(
        ["Overview", "Data analysis", "Detection and review", "Comparison", "History"]
    )
    with overview_tab:
        overview(audit, run_id)
    with data_tab:
        data_analysis(frame, summary, missing, variable)
    with detect_tab:
        if run_id is None:
            st.info("Run the study to see detection scores and the review queue.")
        else:
            detection_tab(run_id, variable, percent, mode, repeat)
    with compare_tab:
        if run_id is None:
            st.info("Run the study to compare clean, corrupted, and fixed data.")
        else:
            comparison_tab(run_id, variable, percent, mode, model, repeat)
    with past_tab:
        history_tab(variable, percent, mode, model)


if __name__ == "__main__":
    main()
else:
    main()
