# Owner: M1 | Provides: TITLE, load(), build_tab() for Model 1.
import functools
import html
import json
import time

import gradio as gr
import joblib
import pandas as pd
import plotly.graph_objects as go

import data
import monitoring
from ai_lab.common import (
    confidence_label,
    explanation_bar,
    feedback_row,
    model_dir_if_ready,
    not_trained_card,
)
from config import DATASET_DIR, MODELS_DIR
from prep.prep_matches import SPORTS
from training.features_m1 import build_match_row

TITLE = "Match Winner"


@functools.lru_cache(maxsize=1)
def _team_table() -> pd.DataFrame:
    path = DATASET_DIR / "team_features.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _country_names() -> dict[str, str]:
    nocs = data.get_data().get("nocs", pd.DataFrame())
    if nocs.empty or not {"code", "country"}.issubset(nocs.columns):
        return {}
    return dict(zip(nocs["code"], nocs["country"]))


def _team_choices(sport: str, gender: str) -> list[tuple[str, str]]:
    teams = _team_table()
    if teams.empty:
        return []
    sub = teams[(teams["sport"] == sport) & (teams["gender"] == gender)]
    names = _country_names()
    choices = [
        (f"{names.get(r.country_code, r.country_code)} ({r.country_code})", r.team_code)
        for r in sub.itertuples()
    ]
    return sorted(choices, key=lambda item: item[0])


def _read_metadata() -> dict:
    meta_path = MODELS_DIR / "m1" / "metadata.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load():
    """Lazily load model 1 pipeline, metadata, and team features, or return None if missing."""
    model_dir = model_dir_if_ready("m1")
    if model_dir is None:
        return None
    pipeline = joblib.load(model_dir / "model.joblib")
    metadata = _read_metadata()
    teams = _team_table().set_index("team_code")
    return {"dir": model_dir, "pipeline": pipeline, "metadata": metadata, "teams": teams}


def _team_label(teams: pd.DataFrame, team_code: str, names: dict[str, str]) -> str:
    if team_code in teams.index:
        cc = str(teams.loc[team_code, "country_code"])
        return f"{names.get(cc, cc)} ({cc})"
    return team_code


def _empty_explanation(message: str = "Run a prediction to see feature contributions.") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title="Feature Contributions",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f9fafb",
        margin=dict(t=40, b=20, l=20, r=20),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=13, color="#4b5563"),
    )
    return fig


def _update_teams(sport: str, gender: str):
    choices = _team_choices(sport, gender)
    val_a = choices[0][1] if len(choices) > 0 else None
    val_b = choices[1][1] if len(choices) > 1 else val_a
    return (
        gr.update(choices=choices, value=val_a),
        gr.update(choices=choices, value=val_b),
    )


def _predict(sport: str, gender: str, team_a: str | None, team_b: str | None, prev_inf_id: str):
    if not team_a or not team_b:
        return (
            '<div class="paris-card"><p>Please select both Team A and Team B.</p></div>',
            _empty_explanation("Select two teams first."),
            prev_inf_id,
        )
    if team_a == team_b:
        return (
            '<div class="paris-card"><p><strong>Team A and Team B must be different.</strong> Please pick two distinct delegations.</p></div>',
            _empty_explanation("Team A and Team B cannot be the same team."),
            prev_inf_id,
        )

    bundle = load()
    if bundle is None:
        return not_trained_card(TITLE, "m1"), _empty_explanation("Model not trained yet."), prev_inf_id

    teams = bundle["teams"]
    pipeline = bundle["pipeline"]
    row_a = teams.loc[team_a]
    row_b = teams.loc[team_b]

    t0 = time.perf_counter()
    row_df = build_match_row(row_a, row_b, sport)
    probs = pipeline.predict_proba(row_df)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    p_b = float(probs[0])
    p_a = float(probs[1])
    a_wins = p_a >= 0.5
    names_map = _country_names()
    label_a = _team_label(teams, team_a, names_map)
    label_b = _team_label(teams, team_b, names_map)
    winner_label = label_a if a_wins else label_b
    conf = max(p_a, p_b)

    # Per-feature log-odds contributions (w_j * scaled_x_j) toward Team A winning.
    transformer = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    x_t = transformer.transform(row_df)[0]
    feat_names = [str(n).removeprefix("diff_") for n in transformer.get_feature_names_out()]
    contribs = (x_t * clf.coef_[0]).astype(float)
    nz = [(n, float(v)) for n, v in zip(feat_names, contribs) if abs(v) > 1e-12]
    if not nz:
        nz = list(zip(feat_names, contribs.tolist()))
    nz.sort(key=lambda item: abs(item[1]))
    exp_fig = explanation_bar([n for n, _ in nz], [v for _, v in nz])
    exp_fig.update_layout(title="Log-Odds Contributions (+ favors Team A, − favors Team B)")

    log_inputs = {
        "sport": sport,
        "gender": gender,
        "team_a": team_a,
        "team_b": team_b,
        **{
            col: float(row_df[col].iloc[0])
            for col in row_df.columns
            if col.startswith("diff_")
        },
    }
    inf_id = monitoring.log_inference(
        model="m1",
        inputs=log_inputs,
        prediction=winner_label,
        confidence=conf,
        latency_ms=latency_ms,
    )

    result_html = f"""
    <div class="paris-card">
      <span class="paris-card-kicker">Hypothetical Rematch Prediction</span>
      <h3>Projected Winner: {html.escape(winner_label)}</h3>
      <p><strong>{html.escape(confidence_label(conf))}</strong> · Latency: {latency_ms:.1f} ms</p>
      <div class="paris-stat-row">
        <div class="paris-stat-chip"><strong>{p_a:.1%}</strong> {html.escape(label_a)} (Team A)</div>
        <div class="paris-stat-chip"><strong>{p_b:.1%}</strong> {html.escape(label_b)} (Team B)</div>
      </div>
    </div>
    """
    return result_html, exp_fig, inf_id


def build_tab() -> None:
    """Build the Model 1 AI Lab sub-tab without loading weights at startup."""
    if model_dir_if_ready("m1") is None:
        gr.HTML(not_trained_card(TITLE, "m1"))
        return

    meta = _read_metadata()
    test_acc = meta.get("test_accuracy")
    test_matches = meta.get("test_matches")
    acc_chip = (
        f'<div class="paris-stat-chip"><strong>{test_acc:.1%}</strong> Test accuracy'
        + (f" ({test_matches} matches)" if test_matches else "")
        + "</div>"
        if test_acc is not None
        else '<div class="paris-stat-chip"><strong>N/A</strong> Test accuracy</div>'
    )

    gr.HTML(
        f"""
        <div class="paris-card">
          <span class="paris-card-kicker">AI Lab · M1 · Logistic Regression</span>
          <h3>{html.escape(TITLE)}</h3>
          <p>
            <strong>Hypothetical rematch simulator:</strong> uses each team's whole-Games Paris 2024
            record (not a real-match forecast). This binary model <strong>cannot predict a draw</strong>.
          </p>
          <div class="paris-stat-row">
            {acc_chip}
            <div class="paris-stat-chip"><strong>5</strong> Team sports</div>
          </div>
        </div>
        """
    )

    default_sport = SPORTS[0]
    default_gender = "M"
    init_choices = _team_choices(default_sport, default_gender)
    init_a = init_choices[0][1] if len(init_choices) > 0 else None
    init_b = init_choices[1][1] if len(init_choices) > 1 else init_a

    with gr.Row():
        sport = gr.Dropdown(choices=SPORTS, value=default_sport, label="Sport")
        gender = gr.Radio([("Men", "M"), ("Women", "W")], value=default_gender, label="Category")
    with gr.Row():
        team_a = gr.Dropdown(choices=init_choices, value=init_a, label="Team A")
        team_b = gr.Dropdown(choices=init_choices, value=init_b, label="Team B")

    predict_btn = gr.Button("Predict Match Winner", variant="primary")
    result_card = gr.HTML()
    explanation_plot = gr.Plot(show_label=False)
    inf_id = gr.State("")
    feedback_row("m1", inf_id)

    sport.change(fn=_update_teams, inputs=[sport, gender], outputs=[team_a, team_b])
    gender.change(fn=_update_teams, inputs=[sport, gender], outputs=[team_a, team_b])
    predict_btn.click(
        fn=_predict,
        inputs=[sport, gender, team_a, team_b, inf_id],
        outputs=[result_card, explanation_plot, inf_id],
    )
