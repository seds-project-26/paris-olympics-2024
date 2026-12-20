# Owner: M4 | Provides: build(filters: dict) -> None for the Arena & Schedule tab.
import html

import gradio as gr
from gradio.context import Context

import data


def _render_placeholder(nocs, sports, medal_types) -> str:
    filtered = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    sport_scope = html.escape(", ".join(sports)) if sports else "All Venues & Sports"
    return f"""
    <div class="paris-section-head">
      <h2 class="paris-section-title">Arena &amp; Schedule</h2>
      <span class="paris-section-tag">Owner: M4</span>
    </div>
    <div class="paris-card">
      <span class="paris-card-kicker paris-card-gold-kicker">Paris 2024 Competition Sites</span>
      <h3>Venue Map &amp; Daily Competition Timeline</h3>
      <p>Ready for M4's geospatial venue map (<code>assets/venues_geo.csv</code>) and session schedule explorer. Active filter: <strong>{sport_scope}</strong>.</p>
      <div class="paris-stat-row">
        <div class="paris-stat-chip"><strong>{len(filtered['schedule']):,}</strong> schedule sessions</div>
        <div class="paris-stat-chip"><strong>{len(filtered['events']):,}</strong> events</div>
      </div>
    </div>
    """


def build(filters: dict) -> None:
    """Build Arena tab placeholder wired to global filters."""
    status = gr.HTML()

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    for comp in inputs:
        comp.change(fn=_render_placeholder, inputs=inputs, outputs=[status])
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_placeholder, inputs=inputs, outputs=[status])
