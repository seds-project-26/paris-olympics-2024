# Owner: M4 | Provides: TITLE, load(), build_tab() for Model 4.
import functools

import gradio as gr

from ai_lab.common import feedback_row, model_dir_if_ready, not_trained_card

TITLE = "Model 4 (rename)"


@functools.lru_cache(maxsize=1)
def load():
    """Lazily load model 4 artifacts from MODELS_DIR / 'm4', or return None if missing."""
    model_dir = model_dir_if_ready("m4")
    if model_dir is None:
        return None
    # TODO(verify): M4 loads serialized model file(s) from model_dir on first inference.
    return {"dir": model_dir}


def build_tab() -> None:
    """Build the Model 4 AI Lab sub-tab without loading weights at startup."""
    if model_dir_if_ready("m4") is None:
        gr.HTML(not_trained_card(TITLE, "m4"))
        return

    inf_id = gr.State("")
    gr.HTML(f'<div class="paris-card"><span class="paris-card-kicker">AI Lab · M4</span><h3>{TITLE}</h3><p>Model ready (loads lazily on first prediction).</p></div>')
    feedback_row("m4", inf_id)
