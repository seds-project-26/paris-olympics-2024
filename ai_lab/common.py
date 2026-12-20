# Owner: M2 | Provides: shared AI Lab UI helpers (confidence_label, explanation_bar, feedback_row).
from pathlib import Path

import gradio as gr
import plotly.graph_objects as go

import monitoring
from config import MODELS_DIR


def model_dir_if_ready(key: str) -> Path | None:
    """Return MODELS_DIR / key if it exists and contains at least one file, else None."""
    path = MODELS_DIR / key
    if path.is_dir() and any(path.iterdir()):
        return path
    return None


def not_trained_card(title: str, key: str) -> str:
    """Render a Paris 2024 styled status card when a model artifact is not present."""
    return f"""
    <div class="paris-card">
      <span class="paris-card-kicker paris-card-gold-kicker">AI Lab · {key.upper()}</span>
      <h3>{title}</h3>
      <p>Model not trained yet. Train and upload <code>{key}-model</code> (<code>production</code>) to W&amp;B to enable live tabular inference, explanations, and monitoring.</p>
    </div>
    """


def confidence_label(p: float | None) -> str:
    """Format a probability/confidence score for display."""
    if p is None:
        return "Confidence: N/A"
    return f"Confidence: {p:.1%}"


def explanation_bar(names: list[str], values: list[float]) -> go.Figure:
    """Render a horizontal feature-importance / explanation bar chart."""
    colors = ["#0081C8" if v >= 0 else "#EE334E" for v in values]
    fig = go.Figure(
        data=[go.Bar(x=values, y=names, orientation="h", marker_color=colors)]
    )
    fig.update_layout(
        title="Feature Contributions",
        font=dict(family="Olympic Sans, sans-serif", color="#111827"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f9fafb",
        margin=dict(t=40, b=20, l=20, r=20),
    )
    return fig


def feedback_row(model_name: str, inference_id) -> tuple[gr.Button, gr.Button, gr.Markdown]:
    """Render thumbs up/down buttons wired to monitoring.log_feedback."""
    with gr.Row():
        up_btn = gr.Button("Helpful", size="sm", variant="primary")
        down_btn = gr.Button("Not helpful", size="sm", variant="secondary")
        status = gr.Markdown("")

    def _submit(inf_id: str, thumbs_up: bool) -> str:
        if not inf_id:
            return "Run a prediction first."
        monitoring.log_feedback(model=model_name, inference_id=inf_id, thumbs_up=thumbs_up)
        return "Feedback recorded."

    up_btn.click(
        fn=lambda inf_id: _submit(inf_id, True),
        inputs=[inference_id],
        outputs=[status],
    )
    down_btn.click(
        fn=lambda inf_id: _submit(inf_id, False),
        inputs=[inference_id],
        outputs=[status],
    )
    return up_btn, down_btn, status
