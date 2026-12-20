# Owner: M4 | Provides: build(filters: dict) -> None for the Athletes tab.
import gradio as gr
from gradio.context import Context

import data


def _render_placeholder(nocs, sports, medal_types) -> str:
    filtered = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    return (
        f"**Athletes tab placeholder (M4)** — "
        f"athletes rows: `{len(filtered['athletes'])}`, "
        f"athlete_disc rows: `{len(filtered['athlete_disc'])}`"
    )


def build(filters: dict) -> None:
    """Build Athletes tab placeholder wired to global filters."""
    gr.Markdown("## Athletes (M4)")
    status = gr.Markdown()

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    for comp in inputs:
        comp.change(fn=_render_placeholder, inputs=inputs, outputs=[status])
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_placeholder, inputs=inputs, outputs=[status])
