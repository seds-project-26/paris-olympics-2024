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


def explanation_bar(
    names: list[str],
    values: list[float],
    as_percent: bool = False,
) -> go.Figure:
    """Render a horizontal feature-importance / explanation bar chart."""
    x_vals = [float(v) * 100.0 for v in values] if as_percent else [float(v) for v in values]
    colors = ["#0081C8" if v >= 0 else "#EE334E" for v in x_vals]
    labels = [f"{v:.0f}%" for v in x_vals] if as_percent else [f"{v:+.2f}" for v in x_vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_vals,
                y=names,
                orientation="h",
                marker_color=colors,
                text=labels,
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "%{y}: %{x:.1f}%<extra></extra>"
                    if as_percent
                    else "%{y}: %{x:+.3f}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Feature Contributions", x=0.01, xanchor="left", font=dict(size=15)),
        font=dict(family="Olympic Sans, sans-serif", color="#111827", size=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f9fafb",
        height=max(240, 44 * max(len(names), 1) + 95),
        margin=dict(t=48, b=28, l=16, r=48),
    )
    fig.update_yaxes(automargin=True, ticksuffix="  ")
    if as_percent:
        top = max(max(x_vals, default=0.0) * 1.22, 15.0)
        fig.update_xaxes(range=[0, min(top, 108.0)], ticksuffix="%", gridcolor="#e5e7eb", zeroline=True, zerolinecolor="#9ca3af")
    else:
        lo = min(min(x_vals, default=0.0), 0.0)
        hi = max(max(x_vals, default=0.0), 0.0)
        pad = max((hi - lo) * 0.22, 0.1)
        fig.update_xaxes(range=[lo - (pad if lo < 0 else 0.05), hi + (pad if hi > 0 else 0.05)], gridcolor="#e5e7eb", zeroline=True, zerolinecolor="#9ca3af")
    return fig


def feedback_row(model_name: str, inference_id) -> tuple[gr.Button, gr.Button, gr.Markdown]:
    """Render neutral, compact thumbs up/down buttons wired to monitoring.log_feedback."""
    with gr.Row(elem_classes=["ailab-feedback-row"]):
        up_btn = gr.Button("Helpful", size="sm", variant="secondary", scale=0, min_width=120)
        down_btn = gr.Button("Not helpful", size="sm", variant="secondary", scale=0, min_width=120)
        status = gr.Markdown("", elem_classes=["ailab-feedback-status"], scale=1)

    def _submit(inf_id: str, thumbs_up: bool) -> str:
        if not inf_id:
            return "Run a prediction first."
        monitoring.log_feedback(model=model_name, inference_id=inf_id, thumbs_up=thumbs_up)
        return "Recorded as helpful." if thumbs_up else "Feedback recorded — thanks."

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
