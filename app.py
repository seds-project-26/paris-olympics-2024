# Owner: M1 | Builds and launches the multi-tab Gradio 6 application.
import os

import gradio as gr

import ai_lab
from tabs import tab1_overview, tab2_global, tab3_athletes, tab4_arena
from tabs.filters import build_filters

with gr.Blocks(title="Paris 2024 Olympics Analytics & AI Lab") as demo:
    filters = build_filters()
    with gr.Tabs():
        with gr.Tab("Overview"):
            tab1_overview.build(filters)
        with gr.Tab("Global"):
            tab2_global.build(filters)
        with gr.Tab("Athletes"):
            tab3_athletes.build(filters)
        with gr.Tab("Arena"):
            tab4_arena.build(filters)
        with gr.Tab("AI Lab"):
            with gr.Tabs():
                for module in ai_lab.MODULES:
                    with gr.Tab(module.TITLE):
                        module.build_tab()


if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("HOST", "localhost"),
        server_port=int(os.environ.get("PORT", 7860)),
        theme=gr.themes.Soft(),
        footer_links=["gradio"],
    )
