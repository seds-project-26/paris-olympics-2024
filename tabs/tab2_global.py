# Owner: M3 | Provides: build(filters: dict) -> None for the Global Standings tab.
import html

import gradio as gr
from gradio.context import Context

import data


def _render_placeholder(nocs, sports, medal_types) -> str:
    filtered = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    scope = html.escape(", ".join(nocs)) if nocs else "All Delegations"
    return f"""
    <div class="paris-section-head">
      <h2 class="paris-section-title">Global Standings</h2>
      <span class="paris-section-tag">Owner: M3</span>
    </div>
    <div class="paris-card">
      <span class="paris-card-kicker">NOC &amp; Continent Analytics</span>
      <h3>Global Medal Leaderboard &amp; Choropleth</h3>
      <p>Ready for M3's continent rollups, per-capita rankings, and interactive world map. Active NOC filter: <strong>{scope}</strong>.</p>
      <div class="paris-stat-row">
        <div class="paris-stat-chip"><strong>{len(filtered['medals']):,}</strong> medal rows</div>
        <div class="paris-stat-chip"><strong>{len(filtered['nocs']):,}</strong> NOCs</div>
        <div class="paris-stat-chip"><strong>{len(filtered['medals_total']):,}</strong> official medal table rows</div>
      </div>
    </div>
    """


def build(filters: dict) -> None:
    """Build Global tab placeholder wired to global filters."""
    status = gr.HTML()

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    for comp in inputs:
        comp.change(fn=_render_placeholder, inputs=inputs, outputs=[status])
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_placeholder, inputs=inputs, outputs=[status])
