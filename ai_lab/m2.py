# Owner: M2 | Provides: TITLE, load(), build_tab() for Model 2.
import functools
import json
import time

import gradio as gr
import joblib
import numpy as np
import pandas as pd

import monitoring
from ai_lab.common import (confidence_label, explanation_bar, feedback_row,
                           model_dir_if_ready, not_trained_card)

TITLE = "Athlete Sponsor Match"
FAMILIES = ["aquatics", "ball", "combat", "endurance", "precision", "racket",
            "strength_skill", "urban"]
INTERESTS = ["music", "gaming", "fashion", "travel", "food", "reading", "outdoors", "screen"]


def _cluster_name(g: pd.DataFrame) -> str:
    events = g["n_events"].clip(upper=3).mean()
    if (g["medal_points"] > 0).mean() > 0.5:
        return "Multi-event stars" if events > 2 else "Single-event medallists"
    if g["reached_final"].mean() > 0.5:
        return "Finalists"
    if events > 1.8:
        return "Multi-event challengers"
    return "Experienced competitors" if g["age"].mean() > 30 else "Emerging talents"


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
        "meta": json.loads((folder / "meta.json").read_text()),
        "athletes": athletes,
        "brands": pd.read_csv(folder / "brands_encoded.csv"),
        "names": {c: _cluster_name(g) for c, g in athletes.groupby("cluster")},
    }


def assign_cluster(bundle, age, family, events, points, final):
    """Return (cluster id, confidence from the two nearest centres)."""
    numeric = pd.DataFrame([{"age": age, "n_events": min(events, 3),
                             "medal_points": np.log1p(points), "reached_final": int(final)}])
    scaled = dict(zip(numeric.columns, bundle["scaler"].transform(numeric)[0]))
    scaled[f"family_{family}"] = 0.7  # same sport weight as training
    row = pd.DataFrame([[scaled.get(c, 0.0) for c in bundle["meta"]["feature_columns"]]],
                       columns=bundle["meta"]["feature_columns"])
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
        results.append({"brand": b["brand"], "category": b["category"],
                        "score": sum(parts.values()), "parts": parts, "shared": shared})
    return sorted(results, key=lambda r: r["score"], reverse=True)[:3]


def _predict(age, family, events, points, final, interests):
    bundle = load()
    start = time.perf_counter()
    cluster, confidence = assign_cluster(bundle, age, family, events, points, final)
    top = score_brands(bundle["brands"], age, family, points, final, interests or [])
    inputs = {"age": age, "sport_family": family, "n_events": events,
              "medal_points": points, "reached_final": bool(final), "interests": interests}
    inf_id = monitoring.log_inference(
        "m2", inputs, top[0]["brand"] if top else "none", confidence,
        (time.perf_counter() - start) * 1000)

    g = bundle["athletes"].query("cluster == @cluster")
    text = (f"### {bundle['names'][cluster]}\n"
            f"{len(g):,} athletes in this group: average age {g['age'].mean():.0f}, "
            f"{(g['medal_points'] > 0).mean():.0%} medallists, "
            f"{g['reached_final'].mean():.0%} finalists.\n\n"
            f"{confidence_label(confidence)} (cluster distance, not a probability)\n\n")
    if not top:
        return text + "No brand matches this age, sport or interests.", None, inf_id
    for i, r in enumerate(top, 1):
        shared = ", ".join(r["shared"]) or "none"
        text += (f"{i}. **{r['brand']}** ({r['category']}): match {r['score']:.0%}, "
                 f"shared interests: {shared}\n")
    text += "\n*Brands are fictional and the match rules are our own assumptions.*"
    chart = explanation_bar(list(top[0]["parts"]), list(top[0]["parts"].values()))
    chart.update_layout(title=f"Why {top[0]['brand']}")
    
    return text, chart, inf_id


def _search(query):
    df = load()["athletes"]
    for word in (query or "").split():
        df = df[df["name"].str.contains(word, case=False, regex=False, na=False)]
    choices = [(f"{r.name} ({r.country_code})", int(r.code))
               for r in df.head(30).itertuples(index=False)] if query else []
    return gr.update(choices=choices, value=None)


def _fill(code):
    if code is None:
        return [gr.update()] * 6
    a = load()["athletes"].query("code == @code").iloc[0]
    return [int(a["age"]), a["sport_family"], int(min(a["n_events"], 3) or 1),
            int(a["medal_points"]), bool(a["reached_final"]),
            [i for i in INTERESTS if a[f"interest_{i}"]]]


def build_tab() -> None:
    """Build the Model 2 AI Lab sub-tab without loading weights at startup."""
    if model_dir_if_ready("m2") is None:
        gr.HTML(not_trained_card(TITLE, "m2"))
        return

    inf_id = gr.State("")
    with gr.Row():
        query = gr.Textbox(label="Start from a real athlete (optional)", placeholder="Name, then Enter")
        pick = gr.Dropdown(label="Matches", choices=[], value=None)
    with gr.Row():
        age = gr.Slider(18, 70, value=25, step=1, label="Age")
        family = gr.Dropdown(FAMILIES, value="aquatics", label="Sport family")
        events = gr.Slider(1, 3, value=1, step=1, label="Events (3 = three or more)")
    with gr.Row():
        points = gr.Number(value=0, minimum=0, precision=0, label="Medal points (gold 3, silver 2, bronze 1)")
        final = gr.Checkbox(label="Reached a final")
        interests = gr.CheckboxGroup(INTERESTS, label="Interests")
    button = gr.Button("Find sponsors", variant="primary")
    result = gr.Markdown()
    chart = gr.Plot()
    feedback_row("m2", inf_id)

    inputs = [age, family, events, points, final, interests]
    query.submit(_search, query, pick)
    pick.change(_fill, pick, inputs)
    button.click(_predict, inputs, [result, chart, inf_id])
