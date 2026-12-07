"""Build a compact task physiology dashboard from the saved comparison tables."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model_validation.workload.centered_workload_validation import centered_task_tables
from model_validation.workload.physiology_figures import correlation_notes

SIGNED = [(0, "#285D8A"), (0.5, "#F8FAFC"), (1, "#B34D2F")]


def _series(key, label, unit, source, *, signed=False, scale=None):
    return {
        "value": f"{key}_mean", "count": f"{key}_n", "label": label, "unit": unit, "source": source,
        "signed": signed, "scale": scale or key,
    }


UTIL = _series("utilization_pct", "Model overall utilization", "%", "model")
PERCEPTUAL = _series("perceptual_pct", "Model perceptual utilization", "%", "model")
BLINK = _series("blink_rate_per_min", "Pilot blink rate", "blinks/min", "pilot")
PUPIL = _series("pupil_change_mm", "Pilot pupil change", "mm", "pilot", signed=True)
SWITCH = _series("hitls_aoi_switch_rate", "Pilot AoI switching", "switches/min", "pilot")
DWELL = _series("hitls_target_dwell_pct", "Pilot target dwell", "%", "pilot")
FIXATION = _series("hitls_fixation_rate", "Pilot fixation rate", "fixations/min", "pilot")
DURATION = _series("hitls_fixation_duration_ms", "Pilot mean fixation duration", "ms", "pilot")


def _dashboard_views(data, *, centered=False):
    suffix = "_trend" if centered else ""
    pupil = pd.read_csv(data / f"task_pupil_comparison{suffix}.csv")
    blink = pd.read_csv(data / f"task_blink_comparison{suffix}.csv")
    attention = pd.read_csv(data / f"task_attention_comparison{suffix}.csv")
    if centered:
        pupil = pupil.rename(columns={
            "utilization_change_pp_mean": "utilization_pct_mean",
            "utilization_change_pp_n": "utilization_pct_n",
        })
    views = [
        ("Pupil diameter", pupil, [(UTIL, PUPIL, "")]),
        ("Blink rate", blink, [(UTIL, BLINK, "")]),
        ("AoI and workload", attention, [(PERCEPTUAL, SWITCH, "Switching"), (PERCEPTUAL, DWELL, "Dwell")]),
        ("Fixations and workload", attention, [(UTIL, FIXATION, "Rate"), (UTIL, DURATION, "Duration")]),
        ("AoI switching agreement", attention, [(
            _series("mitls_aoi_switch_rate", "Model AoI switching", "switches/min", "gaze", scale="switch"),
            _series("hitls_aoi_switch_rate", "Pilot AoI switching", "switches/min", "gaze", scale="switch"), "",
        )]),
        ("Fixation agreement", attention, [
            (_series("mitls_fixation_rate", "Model visual-target bout rate", "bouts/min", "gaze", scale="rate"),
             _series("hitls_fixation_rate", "Pilot fixation rate", "fixations/min", "gaze", scale="rate"), "Rate"),
            (_series("mitls_fixation_duration_ms", "Model mean bout duration", "ms", "gaze", scale="duration"),
             _series("hitls_fixation_duration_ms", "Pilot mean fixation duration", "ms", "gaze", scale="duration"),
             "Duration"),
        ]),
    ]
    if centered:
        def delta(item):
            return {**item, "label": "Δ " + item["label"], "signed": True,
                    "unit": "pp" if item["unit"] == "%" else item["unit"]}

        views = [(label, table, [(delta(left), delta(right), metric) for left, right, metric in comparisons])
                 for label, table, comparisons in views]
    return views


def _mask_pairs(frame, comparisons):
    frame = frame.sort_values(["condition", "task_order"], kind="stable").copy()
    metrics, eligibility = {}, {}
    for left, right, _ in comparisons:
        paired = frame[left["value"]].notna() & frame[right["value"]].notna()
        for item in (left, right):
            key = item["value"]
            metrics[key] = item
            eligibility[key] = eligibility.get(key, False) | paired
    for key, mask in eligibility.items():
        frame[key] = frame[key].where(mask)
    return frame, list(metrics.values())


def _heatmap(frame, comparisons, conditions, *, anchor=None):
    frame, series = _mask_pairs(frame, comparisons)
    keys = ["condition", "procedure", "task_object", "task_value"]
    if anchor is None:
        frame = frame.dropna(subset=[item["value"] for item in series], how="all")
    else:
        frame = anchor[keys].merge(frame, on=keys, how="left", validate="one_to_one")
    notes = correlation_notes(frame, [(label, left["value"], right["value"])
                                      for left, right, label in comparisons], conditions)
    groups = [frame[frame["condition"].eq(condition)] for condition in conditions]
    maximum_tasks = max(len(group) for group in groups)
    fig = make_subplots(rows=len(conditions), cols=1, shared_xaxes=True,
                        vertical_spacing=0.095, subplot_titles=conditions)

    scales = {}
    for item in series:
        scales.setdefault(item["scale"], []).append(item)
    axes = {}
    for index, (key, items) in enumerate(scales.items()):
        values = pd.concat([frame[item["value"]] for item in items]).dropna()
        item = items[0]
        limit = max(values.abs().max(), 0.01) if not values.empty else 1
        colors = SIGNED if item["signed"] else {
            "model": [[0, "#EAF2FA"], [1, "#1C507D"]],
            "pilot": [[0, "#F9EEE7"], [1, "#A14327"]],
            "gaze": [[0, "#EFF2F8"], [1, "#414C85"]],
        }[item["source"]]
        axis = "coloraxis" if index == 0 else f"coloraxis{index + 1}"
        axes[key] = axis
        unit = item["unit"] if all(entry["unit"] == item["unit"] for entry in items) else "events/min"
        fig.update_layout(**{axis: dict(
            cmin=-limit if item["signed"] else 0, cmax=limit, colorscale=colors,
            colorbar=dict(title=dict(text=unit, side="top"), len=0.78 / len(scales), thickness=10,
                          x=1.018, y=0.91 - (index + 0.5) * 0.78 / len(scales), yanchor="middle",
                          tickfont=dict(size=10), outlinewidth=0),
        )})

    for row, (condition, group) in enumerate(zip(conditions, groups), start=1):
        x = np.arange(1, len(group) + 1)
        tasks = group["task_object"].fillna("").astype(str).map(escape)
        values = group["task_value"].fillna("").astype(str).map(escape)
        names = tasks + (" · " + values).where(values.ne(""), "")
        procedures = group["procedure"].fillna("").astype(str).map(escape)
        for i, item in enumerate(series):
            counts = group[item["count"]].fillna(0).astype(int)
            custom = np.array(list(zip(names, procedures, counts)), dtype=object).reshape(1, len(x), 3)
            fig.add_trace(go.Heatmap(
                x=x, y=[i], z=[group[item["value"]].tolist()], customdata=custom,
                coloraxis=axes[item["scale"]], xgap=1, ygap=3, hoverongaps=False, name=item["label"],
                hovertemplate=(f"{escape(condition)} · task %{{x}}<br><b>%{{customdata[0]}}</b>"
                               f"<br>%{{customdata[1]}}<br>{escape(item['label'])}: "
                               f"%{{z:.2f}} {escape(item['unit'])}<br>Contributors: %{{customdata[2]}}<extra></extra>"),
            ), row=row, col=1)
        for boundary in x[procedures.ne(procedures.shift()).to_numpy()][1:]:
            fig.add_vline(x=boundary - 0.5, line_width=1, line_color="#647488", row=row, col=1)
        fig.update_yaxes(row=row, col=1, tickmode="array", tickvals=list(range(len(series))),
                         ticktext=[item["label"] for item in series], range=(len(series) - 0.5, -0.5),
                         fixedrange=True, showgrid=False, zeroline=False)
        fig.update_xaxes(row=row, col=1, range=(0.5, maximum_tasks + 0.5), dtick=5, fixedrange=True,
                         showgrid=False, zeroline=False)
        fig.layout.annotations[row - 1].text = f"<b>{escape(condition)}</b>  ·  {escape(notes[condition])}"
        fig.layout.annotations[row - 1].update(x=0, xanchor="left", font=dict(size=12))
    fig.update_xaxes(title_text="Matched task in scenario order", row=len(conditions), col=1)
    if any(col["value"] == "pupil_change_mm_mean" for col in series):
        footer = "SmartEye pupil quality >50%. "
    else:
        footer = ""
    fig.add_annotation(xref="paper", yref="paper", x=0, y=-0.15, showarrow=False, xanchor="left",
                       align="left", text=f"{escape(footer)}<b>Pooled</b> · {escape(notes['Pooled'])}",
                       font=dict(size=11))
    fig.update_layout(height=max(460, 260 + len(series) * 62), margin=dict(l=230, r=105, t=39, b=93),
                      paper_bgcolor="white", plot_bgcolor="#EDF0F3", font=dict(color="#1F2B36", size=12))
    return fig


def run_analysis(run, *, refresh_centered=False):
    output = run / "physiology_exploration"
    metadata = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))
    conditions = list(metadata["conditions"])
    data = output / "data"
    if refresh_centered or any(not (data / f"task_{metric}_comparison_trend.csv").is_file()
                               for metric in ("pupil", "blink", "attention")):
        centered_task_tables(run)
    raw = _dashboard_views(data)
    centered = _dashboard_views(data, centered=True)
    sections, buttons = [], []
    for i, ((label, raw_table, raw_specs), (_, centered_table, centered_specs)) in enumerate(
        zip(raw, centered, strict=True),
    ):
        masked, series = _mask_pairs(raw_table, raw_specs)
        anchor = masked.dropna(subset=[item["value"] for item in series], how="all")
        for mode, table, specs in [("raw", raw_table, raw_specs), ("centered", centered_table, centered_specs)]:
            initial = i == 0 and mode == "raw"
            figure = _heatmap(table, specs, conditions, anchor=anchor if mode == "centered" else None)
            html = figure.to_html(full_html=False, include_plotlyjs=initial,
                                  config={"displayModeBar": False, "responsive": True})
            hidden = "" if initial else " hidden"
            sections.append(f'<section id="view-{i}-{mode}"{hidden}>{html}</section>')
        pressed = "false" if i else "true"
        buttons.append(f'<button aria-pressed="{pressed}" data-view="{i}" '
                       f'aria-controls="view-{i}-raw view-{i}-centered">{escape(label)}</button>')
    result = output / "task_physiology_heatmaps.html"
    result.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task physiology comparisons</title>
<style>
body {{margin:0;background:#f2f5f7;color:#1f2b36;font:15px system-ui,sans-serif}}
main {{max-width:1320px;margin:0 auto;padding:24px}}
h1 {{font-size:25px;margin:0 0 14px}}
nav {{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}}
.view-mode {{display:flex;gap:8px;align-items:center;margin:0 0 12px}}
.view-mode span {{font-weight:600;margin-right:4px}}
button {{font:inherit;border:1px solid #bbc8d2;border-radius:6px;background:#fff;color:#263748;padding:7px 12px;cursor:pointer}}
button[aria-pressed=true] {{color:white;background:#214b6c;border-color:#214b6c}}
button:focus-visible {{outline:2px solid #a14327;outline-offset:2px}}
p {{margin:0 0 11px;color:#485869;font-size:13px}}
section {{background:white;border:1px solid #d8e0e7;border-radius:8px;min-width:990px}}
.charts {{overflow-x:auto}}
</style>
</head>
<body><main>
<h1>Task physiology comparisons</h1>
<nav aria-label="Comparison views">{''.join(buttons)}</nav>
<div class="view-mode" role="group" aria-label="Display mode">
<span>Display</span>
<button data-mode="raw" aria-pressed="true">Original</button>
<button data-mode="centered" aria-pressed="false">Centered</button>
</div>
<p>Hover for the task name, exact value, and count. Vertical lines mark procedure changes. Gray cells have no matched value.</p>
<p id="centered-note" hidden>Centered values show differences from each pilot’s or model run’s median.
Utilization and pupil reference the scenario. Other measures reference eligible task values.</p>
<div class="charts">{''.join(sections)}</div>
</main>
<script>
let view = "0";
let mode = "raw";
let panel = document.getElementById("view-0-raw");
const viewButtons = [...document.querySelectorAll("[data-view]")];
const modeButtons = [...document.querySelectorAll("[data-mode]")];
function selectPanel() {{
  panel.hidden = true;
  panel = document.getElementById(`view-${{view}}-${{mode}}`);
  panel.hidden = false;
  document.getElementById("centered-note").hidden = mode !== "centered";
  viewButtons.forEach(button => button.setAttribute("aria-pressed", button.dataset.view === view));
  modeButtons.forEach(button => button.setAttribute("aria-pressed", button.dataset.mode === mode));
  requestAnimationFrame(() => Plotly.Plots.resize(panel.querySelector(".js-plotly-plot")));
}}
viewButtons.forEach(button => button.addEventListener("click", () => {{ view = button.dataset.view; selectPanel(); }}));
modeButtons.forEach(button => button.addEventListener("click", () => {{ mode = button.dataset.mode; selectPanel(); }}));
</script>
</body></html>""", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing validation run with saved task comparisons")
    parser.add_argument("--refresh-centered", action="store_true", help="Recalculate centered task comparison tables")
    args = parser.parse_args()
    run_analysis(args.run.resolve(), refresh_centered=args.refresh_centered)
