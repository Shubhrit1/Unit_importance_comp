"""Plain-language notes filled only from computed numbers."""

from __future__ import annotations

import numpy as np


def _num(value: object, digits: int = 2) -> str | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return f"{number:.{digits}f}"


def _pct(value: object) -> str | None:
    text = _num(value, 1)
    return None if text is None else f"{text}%"


def build_notes(context: dict) -> list[str]:
    """Turn one saved slice into sentences. Missing numbers are left unsaid."""
    notes: list[str] = []
    label = context.get("variable_label") or "This variable"
    unit = context.get("original_unit") or "its recorded unit"
    alternate = context.get("alternate_unit") or "the other unit"
    factor = _num(context.get("factor"), 5)
    percent = context.get("percent")
    mode = context.get("mode")
    realized = _pct(None if context.get("realized_percent") is None else float(context["realized_percent"]))
    if percent is not None and realized is not None:
        if mode == "whole_site":
            notes.append(
                f"{label}: the request was to convert {percent}% of positive values, "
                f"but whole sites cannot be split, so {realized} were converted. "
                f"Sites used: {context.get('sites_text') or 'none'}."
            )
        else:
            notes.append(
                f"{label}: {percent}% of positive values were requested and {realized} were converted, "
                f"by multiplying by {factor} ({unit} to {alternate})."
            )
    elif factor is not None:
        notes.append(f"The conversion multiplies the recorded {unit} value by {factor} to imitate {alternate}.")

    mean_clean = _num(context.get("mean_clean"))
    mean_corrupted = _num(context.get("mean_corrupted"))
    mean_fixed = _num(context.get("mean_fixed"))
    if mean_clean and mean_corrupted and mean_fixed:
        notes.append(
            f"Across seeds, the mean is {mean_clean} {unit} on the clean column, "
            f"{mean_corrupted} after injection, and {mean_fixed} after automatic conversion."
        )

    if context.get("mode") == "random_row":
        theory = _num(context.get("mean_theory"))
        gap = _num(context.get("mean_gap"), 3)
        p_text = _num(context.get("p"), 3)
        if theory and gap and p_text and mean_corrupted:
            notes.append(
                f"The random-row formula uses p={p_text} and predicts mean {theory}. "
                f"The observed mean differs from that prediction by {gap}. "
                "A single draw does not convert exactly the average value, so a small gap is expected. "
                "The same comparison for E[x^2] is in the table."
            )
    elif context.get("mode") == "whole_site":
        notes.append(
            "The random-row moment formula is an average over scattered rows. "
            "It is not the target for whole-site injection, and the table shows it only as a contrast."
        )

    d_clean = _num(context.get("cohens_d_clean"), 3)
    d_corrupted = _num(context.get("cohens_d_corrupted"), 3)
    if d_clean and d_corrupted:
        notes.append(
            f"Cohen's d for disease minus no disease moves from {d_clean} on the clean column "
            f"to {d_corrupted} on the corrupted column. The Welch test in the table is the matching comparison."
        )

    model = context.get("model_label") or "The selected model"
    for item in context.get("paired") or []:
        diff = _num(item.get("mean_diff"), 3)
        low = _num(item.get("diff_low"), 3)
        high = _num(item.get("diff_high"), 3)
        p_value = _num(item.get("p_value"), 3)
        dz = _num(item.get("cohens_dz"), 2)
        if not diff:
            continue
        interval = f" The 95% interval for the paired difference is {low} to {high}." if low and high else ""
        test = f" Paired t-test p = {p_value}." if p_value else ""
        size = f" Cohen's dz for the paired differences is {dz}." if dz else ""
        direction = "higher than" if float(item["mean_diff"]) > 0 else "lower than" if float(item["mean_diff"]) < 0 else "the same as"
        notes.append(
            f"{model}, {item.get('metric')}, {item.get('contrast')}: the mean score is {diff} {direction} the clean score."
            f"{interval}{test}{size}"
        )

    precision = _num(context.get("precision"), 3)
    recall = _num(context.get("recall"), 3)
    false_alarms = _num(context.get("false_alarms"), 1)
    residual = _pct(None if context.get("residual_rate") is None else 100 * float(context["residual_rate"]))
    false_change = _pct(None if context.get("false_change_rate") is None else 100 * float(context["false_change_rate"]))
    if precision or recall:
        bits = []
        if precision:
            bits.append(f"precision {precision}")
        if recall:
            bits.append(f"recall {recall}")
        if false_alarms:
            bits.append(f"mean false alarms per seed {false_alarms}")
        sentence = "Held-out detection has " + ", ".join(bits) + "."
        if residual:
            sentence += f" After automatic conversion, {residual} of the injected values still do not match the original."
        if false_change:
            sentence += f" {false_change} of the untouched positive values were changed."
        notes.append(sentence)

    if context.get("synthetic"):
        ambiguous = _num(context.get("n_ambiguous"), 1)
        auto_recall = _num(context.get("auto_recall"), 3)
        sentence = (
            f"{label} is synthetic. Its kilogram and pound ranges overlap, "
            "so a value inside both ranges is queued instead of converted."
        )
        if ambiguous:
            sentence += f" On the held-out rows there are on average {ambiguous} values inside both ranges."
        if auto_recall:
            sentence += f" Recall of automatic conversion alone is {auto_recall}."
        notes.append(sentence)
    return notes
