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


def confidence_label(p: float | None) -> str:
    """Format a probability/confidence score for display."""
    if p is None:
        return "Confidence: N/A"
    return f"Confidence: {p:.1%}"


def explanation_bar(names: list[str], values: list[float]) -> go.Figure:
    """Render a horizontal feature-importance / explanation bar chart."""
    fig = go.Figure(
        data=[go.Bar(x=values, y=names, orientation="h")]
    )
    fig.update_layout(
        title="Feature Contributions",
        margin=dict(t=40, b=20, l=20, r=20),
    )
    return fig


def feedback_row(model_name: str, inference_id) -> tuple[gr.Button, gr.Button, gr.Markdown]:
    """Render thumbs up/down buttons wired to monitoring.log_feedback."""
    with gr.Row():
        up_btn = gr.Button("👍 Helpful", size="sm")
        down_btn = gr.Button("👎 Not helpful", size="sm")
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
