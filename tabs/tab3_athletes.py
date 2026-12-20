# Owner: M4 | Provides: build(filters: dict) -> None for the Athletes tab.
import html

import gradio as gr
from gradio.context import Context

import data


def _render_placeholder(nocs, sports, medal_types) -> str:
    filtered = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    sport_scope = html.escape(", ".join(sports)) if sports else "All 45 Disciplines"
    return f"""
    <div class="paris-section-head">
      <h2 class="paris-section-title">Featured Athletes</h2>
      <span class="paris-section-tag">Owner: M4</span>
    </div>
    <div class="paris-card">
      <span class="paris-card-kicker">Biometrics &amp; Demographics</span>
      <h3>Athlete Profiles, Age &amp; Physical Distributions</h3>
      <p>Ready for M4's height/weight/age charts, gender split, and multi-discipline explorer. Active sport filter: <strong>{sport_scope}</strong>.</p>
      <div class="paris-stat-row">
        <div class="paris-stat-chip"><strong>{len(filtered['athletes']):,}</strong> athletes</div>
        <div class="paris-stat-chip"><strong>{len(filtered['athlete_disc']):,}</strong> athlete × discipline rows</div>
      </div>
    </div>
    """


def build(filters: dict) -> None:
    """Build Athletes tab placeholder wired to global filters."""
    status = gr.HTML()

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    for comp in inputs:
        comp.change(fn=_render_placeholder, inputs=inputs, outputs=[status])
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_placeholder, inputs=inputs, outputs=[status])
