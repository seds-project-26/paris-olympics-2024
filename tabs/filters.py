# Owner: M1 | Provides: build_filters() -> dict of global Gradio filter components.
import gradio as gr

import data


def build_filters() -> dict:
    """Build the global filter controls in a gr.Sidebar (verified in gradio==6.34.0)."""
    noc_choices, sport_choices = data.filter_options(data.get_data())
    container = gr.Sidebar(label="Global Filters") if hasattr(gr, "Sidebar") else gr.Row()

    with container:
        noc = gr.Dropdown(
            choices=noc_choices,
            value=[],
            multiselect=True,
            label="NOC / Country",
        )
        sport = gr.Dropdown(
            choices=sport_choices,
            value=[],
            multiselect=True,
            label="Sport (Discipline)",
        )
        medal = gr.CheckboxGroup(
            choices=data.MEDAL_TYPES,
            value=[],
            label="Medal Type",
        )

    return {"noc": noc, "sport": sport, "medal": medal}
