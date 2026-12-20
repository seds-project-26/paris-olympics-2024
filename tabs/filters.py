# Owner: M1 | Provides: build_filters() -> dict of global Gradio filter components.
import gradio as gr

import data


def build_filters() -> dict:
    """Build the global filter controls in a Paris 2024 styled gr.Sidebar."""
    noc_choices, sport_choices = data.filter_options(data.get_data())
    container = (
        gr.Sidebar(label="Global Filters", elem_id="paris-sidebar")
        if hasattr(gr, "Sidebar")
        else gr.Row()
    )

    with container:
        gr.HTML(
            """
            <div class="paris-sidebar-brand">
              <div class="paris-sidebar-title">Global Filters</div>
              <div class="paris-sidebar-sub">Slice all analytic views by delegation, sport, and medal tier.</div>
            </div>
            """,
            elem_classes=["paris-sidebar-header-block"],
        )
        noc = gr.Dropdown(
            choices=noc_choices,
            value=[],
            multiselect=True,
            label="NOC / Country",
            info="Select one or more delegations",
        )
        sport = gr.Dropdown(
            choices=sport_choices,
            value=[],
            multiselect=True,
            label="Sport (Discipline)",
            info="Filter across 45 Olympic disciplines",
        )
        medal = gr.CheckboxGroup(
            choices=data.MEDAL_TYPES,
            value=[],
            label="Medal Type",
        )
        reset_btn = gr.Button("Reset All Filters", elem_id="reset-filters-btn")
        reset_btn.click(fn=lambda: ([], [], []), inputs=[], outputs=[noc, sport, medal])

    return {"noc": noc, "sport": sport, "medal": medal}
