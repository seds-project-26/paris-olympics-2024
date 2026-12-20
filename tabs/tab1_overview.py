# Owner: M3 | Provides: build(filters: dict) -> None for the Overview tab.
import gradio as gr
import plotly.graph_objects as go
from gradio.context import Context

import data


def _render_overview(nocs, sports, medal_types):
    filtered = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    athletes = filtered["athletes"]
    medals = filtered["medals"]

    total_athletes = int(len(athletes))

    if not medals.empty and "medal_type" in medals.columns:
        counts = medals["medal_type"].dropna().value_counts()
    else:
        counts = None

    if counts is not None and not counts.empty:
        fig = go.Figure(
            data=[go.Pie(labels=counts.index.tolist(), values=counts.values.tolist(), hole=0.5)]
        )
        fig.update_layout(title="Medal Breakdown", margin=dict(t=40, b=20, l=20, r=20))
    else:
        fig = go.Figure()
        fig.update_layout(
            title="Medal Breakdown (no matching rows)",
            margin=dict(t=40, b=20, l=20, r=20),
        )

    return total_athletes, fig


def build(filters: dict) -> None:
    """Build Overview tab: athletes KPI and medal breakdown donut wired to global filters."""
    gr.Markdown("## Overview (M3)")
    athletes_kpi = gr.Number(label="Total Athletes (filtered)", value=0, precision=0)
    medal_donut = gr.Plot(label="Medals Donut")

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    outputs = [athletes_kpi, medal_donut]
    for comp in inputs:
        comp.change(fn=_render_overview, inputs=inputs, outputs=outputs)
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_overview, inputs=inputs, outputs=outputs)
