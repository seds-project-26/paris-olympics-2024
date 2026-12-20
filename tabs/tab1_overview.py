# Owner: M3 | Provides: build(filters: dict) -> None for the Overview tab.
import gradio as gr
import plotly.graph_objects as go
from gradio.context import Context

import data


def _render_placeholder(nocs, sports, medal_types) -> str:
    filtered = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    return (
        f"**Overview (M3)** — "
        f"medals rows: `{len(filtered['medals'])}`, "
        f"nocs rows: `{len(filtered['nocs'])}`"
    )


def build(filters: dict) -> None:
    """Build Overview tab: athletes KPI and medal breakdown donut wired to global filters."""
    gr.Markdown("## Overview (M3)")
    status = gr.Markdown()

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    for comp in inputs:
        comp.change(fn=_render_placeholder, inputs=inputs, outputs=status)
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_placeholder, inputs=inputs, outputs=status)
