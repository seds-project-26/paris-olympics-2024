# Owner: M2 | Provides: TITLE, load(), build_tab() for Model 2.
import functools
import html
import json
import time

import gradio as gr
import joblib
import numpy as np
import pandas as pd

import monitoring
from ai_lab.common import (
    explanation_bar,
    feedback_row,
    model_dir_if_ready,
    not_trained_card,
)
from config import MODELS_DIR

TITLE = "Athlete Sponsor Match"
FAMILIES = [
    "aquatics",
    "ball",
    "combat",
    "endurance",
    "precision",
    "racket",
    "strength_skill",
    "urban",
]
FAMILY_LABELS = {
    "aquatics": "Aquatics (Swimming, Diving, Water Polo)",
    "ball": "Ball Sports (Football, Basketball, Volleyball)",
    "combat": "Combat Sports (Boxing, Judo, Fencing, Wrestling)",
    "endurance": "Endurance (Athletics, Cycling, Rowing, Triathlon)",
    "precision": "Precision (Archery, Shooting, Golf, Equestrian, Sailing)",
    "racket": "Racket Sports (Tennis, Badminton, Table Tennis)",
    "strength_skill": "Strength & Skill (Gymnastics, Weightlifting)",
    "urban": "Urban & Action (Skateboarding, Surfing, Climbing, BMX)",
}
INTERESTS = [
    "music",
    "gaming",
    "fashion",
    "travel",
    "food",
    "reading",
    "outdoors",
    "screen",
]
INTEREST_LABELS = {
    "music": "Music & Dance",
    "gaming": "Gaming & Esports",
    "fashion": "Fashion & Style",
    "travel": "Travel",
    "food": "Food & Cooking",
    "reading": "Reading & Books",
    "outdoors": "Outdoors & Nature",
    "screen": "Movies, TV & Streaming",
}
BRAND_DISPLAY_NAMES = {
    "DemoStride": "Veloce Athletics",
    "DemoWave": "Maris Swim",
    "DemoPixel": "PulseGrid Tech",
    "DemoFuel": "VitalCore Nutrition",
    "DemoChrono": "Aurelia Horology",
}


def _display_brand(raw_name: str) -> str:
    return BRAND_DISPLAY_NAMES.get(raw_name, raw_name)


def _cluster_name(g: pd.DataFrame) -> str:
    events = g["n_events"].clip(upper=3).mean()
    if (g["medal_points"] > 0).mean() > 0.5:
        return "Multi-event stars" if events > 2 else "Single-event medallists"
    if g["reached_final"].mean() > 0.5:
        return "Finalists"
    if events > 1.8:
        return "Multi-event challengers"
    return "Experienced competitors" if g["age"].mean() > 30 else "Emerging talents"


def _read_meta() -> dict:
    meta_path = MODELS_DIR / "m2" / "meta.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _athlete_prefill_choices() -> list[tuple[str, int]]:
    path = MODELS_DIR / "m2" / "athlete_clusters.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path, usecols=["code", "name", "country_code"])
    df = df.sort_values(["name", "country_code"], kind="mergesort")
    return [(f"{r.name} ({r.country_code})", int(r.code)) for r in df.itertuples(index=False)]


@functools.lru_cache(maxsize=1)
def load():
    """Lazily load model 2 artifacts from MODELS_DIR / 'm2', or return None if missing."""
    folder = model_dir_if_ready("m2")
    if folder is None:
        return None
    athletes = pd.read_csv(folder / "athlete_clusters.csv")
    return {
        "model": joblib.load(folder / "kmeans.joblib"),
        "scaler": joblib.load(folder / "scaler.joblib"),
        "meta": json.loads((folder / "meta.json").read_text(encoding="utf-8")),
        "athletes": athletes,
        "brands": pd.read_csv(folder / "brands_encoded.csv"),
        "names": {c: _cluster_name(g) for c, g in athletes.groupby("cluster")},
    }


def assign_cluster(bundle, age, family, events, points, final):
    """Return (cluster id, proximity score from the two nearest centres)."""
    numeric = pd.DataFrame(
        [
            {
                "age": age,
                "n_events": min(events, 3),
                "medal_points": np.log1p(points),
                "reached_final": int(final),
            }
        ]
    )
    scaled = dict(zip(numeric.columns, bundle["scaler"].transform(numeric)[0]))
    scaled[f"family_{family}"] = 0.7  # same sport weight as training
    row = pd.DataFrame(
        [[scaled.get(c, 0.0) for c in bundle["meta"]["feature_columns"]]],
        columns=bundle["meta"]["feature_columns"],
    )
    distances = bundle["model"].transform(row)[0]
    first, second = np.sort(distances)[:2]
    return int(distances.argmin()), float(second / (first + second))


def score_brands(brands, age, family, points, final, interests) -> list[dict]:
    """Rule-based match score: sport and interest fit, plus performance."""
    performance = 0.5 * int(final) + 0.5 * min(points, 3) / 3
    results = []
    for b in brands.to_dict("records"):
        if not b["age_min"] <= age <= b["age_max"]:
            continue
        wanted = [i for i in INTERESTS if b[f"interest_{i}"]]
        shared = [i for i in wanted if i in interests]
        if not b[f"family_{family}"] and not shared:
            continue
        half = b["performance_weight"] / 2
        parts = {
            "Sport fit": (1 - half) * 0.6 * b[f"family_{family}"],
            "Shared interests": (1 - half) * 0.4 * len(shared) / max(len(wanted), 1),
            "Performance": half * performance,
        }
        results.append(
            {
                "brand": b["brand"],
                "category": b["category"],
                "score": sum(parts.values()),
                "parts": parts,
                "shared": shared,
            }
        )
    return sorted(results, key=lambda r: r["score"], reverse=True)[:3]


def _predict(age, family, events, gold, silver, bronze, final, interests, prev_inf_id: str):
    bundle = load()
    if bundle is None:
        return (
            not_trained_card(TITLE, "m2"),
            gr.update(value=None, visible=False),
            prev_inf_id,
        )

    g_cnt = max(int(gold or 0), 0)
    s_cnt = max(int(silver or 0), 0)
    b_cnt = max(int(bronze or 0), 0)
    points = 3 * g_cnt + 2 * s_cnt + b_cnt
    selected_interests = interests or []

    start = time.perf_counter()
    cluster, confidence = assign_cluster(bundle, age, family, events, points, final)
    top = score_brands(bundle["brands"], age, family, points, final, selected_interests)
    latency_ms = (time.perf_counter() - start) * 1000.0

    # Keep raw brand key for W&B inference continuity across deployments.
    inputs = {
        "age": age,
        "sport_family": family,
        "n_events": events,
        "medal_points": points,
        "reached_final": bool(final),
        "interests": selected_interests,
    }
    inf_id = monitoring.log_inference(
        "m2",
        inputs,
        top[0]["brand"] if top else "none",
        confidence,
        latency_ms,
    )

    grp = bundle["athletes"].query("cluster == @cluster")
    segment_name = bundle["names"][cluster]
    stats_html = (
        f'<div class="paris-stat-row">'
        f'<div class="paris-stat-chip"><strong>{len(grp):,}</strong> Athletes in segment</div>'
        f'<div class="paris-stat-chip"><strong>{grp["age"].mean():.0f}</strong> Avg. age</div>'
        f'<div class="paris-stat-chip"><strong>{(grp["medal_points"] > 0).mean():.0%}</strong> Medallists</div>'
        f'<div class="paris-stat-chip"><strong>{grp["reached_final"].mean():.0%}</strong> Finalists</div>'
        f"</div>"
    )

    if not top:
        result_html = f"""
        <div class="paris-card m2-result-card">
          <span class="paris-card-kicker">Athlete Segment</span>
          <h3 class="m2-cluster-title">{html.escape(segment_name)}</h3>
          <p class="m2-fit-note">
            <strong>Segment fit: {confidence:.1%}</strong> · Relative proximity to the two closest athlete profiles (not a calibrated probability) · Latency: {latency_ms:.1f} ms
          </p>
          {stats_html}
          <div class="m2-empty-match">No partner brand matches this combination of age, sport family, and interests.</div>
        </div>
        """
        return result_html, gr.update(value=None, visible=False), inf_id

    sponsor_cards = []
    for idx, r in enumerate(top, 1):
        display_name = _display_brand(r["brand"])
        shared_txt = (
            ", ".join(INTEREST_LABELS.get(i, i) for i in r["shared"])
            if r["shared"]
            else "None matched"
        )
        sponsor_cards.append(
            f'<div class="m2-sponsor-item">'
            f'<div class="m2-sponsor-main">'
            f'<span class="m2-sponsor-rank">#{idx}</span>'
            f'<div>'
            f'<div class="m2-sponsor-name">{html.escape(display_name)}</div>'
            f'<div class="m2-sponsor-meta">{html.escape(r["category"].title())} · Shared interests: {html.escape(shared_txt)}</div>'
            f"</div>"
            f"</div>"
            f'<div class="m2-sponsor-score"><strong>{r["score"]:.0%}</strong><span>match</span></div>'
            f"</div>"
        )

    result_html = f"""
    <div class="paris-card m2-result-card">
      <span class="paris-card-kicker">Athlete Segment &amp; Sponsor Match</span>
      <h3 class="m2-cluster-title">{html.escape(segment_name)}</h3>
      <p class="m2-fit-note">
        <strong>Segment fit: {confidence:.1%}</strong> · Relative proximity to the two closest athlete profiles (not a calibrated probability) · Latency: {latency_ms:.1f} ms
      </p>
      {stats_html}
      <div class="m2-sponsor-heading">Top Brand Matches</div>
      <div class="m2-sponsor-list">{"".join(sponsor_cards)}</div>
      <p class="m2-disclaimer">Note: Sponsor brands are fictional and match scores use rule-based weights defined for this demo.</p>
    </div>
    """

    top_display = _display_brand(top[0]["brand"])
    parts = top[0]["parts"]
    chart = explanation_bar(list(parts.keys()), list(parts.values()), as_percent=True)
    chart.update_layout(
        title=dict(
            text=f"Why {top_display} ({top[0]['score']:.0%} Match)",
            x=0.01,
            xanchor="left",
            font=dict(size=15),
        )
    )
    return result_html, gr.update(value=chart, visible=True), inf_id


def _fill(code):
    if code is None:
        return [gr.update()] * 8
    a = load()["athletes"].query("code == @code").iloc[0]
    return [
        int(a["age"]),
        a["sport_family"],
        int(min(a["n_events"], 3) or 1),
        int(a["gold"]),
        int(a["silver"]),
        int(a["bronze"]),
        bool(a["reached_final"]),
        [i for i in INTERESTS if a[f"interest_{i}"]],
    ]


def build_tab() -> None:
    """Build the Model 2 AI Lab sub-tab without loading weights at startup."""
    if model_dir_if_ready("m2") is None:
        gr.HTML(not_trained_card(TITLE, "m2"))
        return

    meta = _read_meta()
    k_val = meta.get("params", {}).get("k", 6)
    prefill_choices = _athlete_prefill_choices()

    gr.HTML(
        f"""
        <div class="paris-card">
          <span class="paris-card-kicker">AI Lab · M2 · K-Means + Sponsor Rules</span>
          <h3>{html.escape(TITLE)}</h3>
          <p>
            Assigns an athlete profile to one of {k_val} Paris 2024 segments and ranks fictional sponsor matches
            by sport fit, shared personal interests, and Games performance.
          </p>
          <div class="paris-stat-row">
            <div class="paris-stat-chip"><strong>{k_val}</strong> Athlete segments</div>
            <div class="paris-stat-chip"><strong>{len(prefill_choices):,}</strong> Adult athletes</div>
            <div class="paris-stat-chip"><strong>{len(BRAND_DISPLAY_NAMES)}</strong> Fictional brands</div>
          </div>
        </div>
        """
    )

    inf_id = gr.State("")

    with gr.Column(elem_classes=["ailab-section-group"]):
        gr.HTML('<div class="ailab-section-title">Quick Prefill (Optional)</div>')
        pick = gr.Dropdown(
            choices=prefill_choices,
            value=None,
            filterable=True,
            num_choices_shown=100,
            label="Load a Paris 2024 athlete",
            info="Type a name to search across all adult Olympians and populate the form below.",
        )

    with gr.Column(elem_classes=["ailab-section-group"]):
        gr.HTML('<div class="ailab-section-title">Athlete Profile</div>')
        with gr.Row():
            age = gr.Slider(18, 70, value=25, step=1, label="Age (years)")
            family = gr.Dropdown(
                choices=[(FAMILY_LABELS[k], k) for k in FAMILIES],
                value="aquatics",
                label="Sport family",
            )

    with gr.Column(elem_classes=["ailab-section-group"]):
        gr.HTML('<div class="ailab-section-title">Competition Results</div>')
        with gr.Row():
            events = gr.Radio(
                choices=[("1 event", 1), ("2 events", 2), ("3+ events", 3)],
                value=1,
                label="Events entered",
            )
            final = gr.Checkbox(label="Reached a final", value=False)
        with gr.Row():
            gold = gr.Number(value=0, minimum=0, precision=0, label="Gold medals (3 pts each)")
            silver = gr.Number(value=0, minimum=0, precision=0, label="Silver medals (2 pts each)")
            bronze = gr.Number(value=0, minimum=0, precision=0, label="Bronze medals (1 pt each)")

    with gr.Column(elem_classes=["ailab-section-group"]):
        gr.HTML('<div class="ailab-section-title">Personal Interests</div>')
        interests = gr.CheckboxGroup(
            choices=[(INTEREST_LABELS[k], k) for k in INTERESTS],
            value=[],
            label="Select athlete interests",
        )

    button = gr.Button("Find Sponsors", variant="primary")
    result = gr.HTML()
    chart = gr.Plot(show_label=False, visible=False)
    feedback_row("m2", inf_id)

    inputs = [age, family, events, gold, silver, bronze, final, interests]
    pick.change(_fill, pick, inputs)
    button.click(_predict, [*inputs, inf_id], [result, chart, inf_id])
