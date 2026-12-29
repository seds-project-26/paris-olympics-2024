# Owner: M4 | Provides: build(filters: dict) -> None for the Arena & Schedule tab.
import gradio as gr
import pandas as pd
import plotly.express as px
from gradio.context import Context

import data


def _paris_time(column: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_dtype(column):  # already local, no timezone
        return column
    return (pd.to_datetime(column, utc=True, errors="coerce")
            .dt.tz_convert("Europe/Paris").dt.tz_localize(None))


def _sessions(nocs, sports, medal_types) -> pd.DataFrame:
    tables = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    df = tables["schedule"]
    if df.empty:
        return df
    if nocs:  # the schedule has no country column: keep sports the country entered
        df = df[df["discipline"].isin(tables["athlete_disc"]["discipline"].dropna())]
    df = df.assign(start=_paris_time(df["start_date"]), end=_paris_time(df["end_date"]))
    df = df.dropna(subset=["start", "end"])
    return df.assign(day=df["start"].dt.strftime("%Y-%m-%d"))


def _gantt(df: pd.DataFrame, day):
    if not df.empty:
        df = df[df["day"] == day]
    if df.empty:
        return px.scatter(title="No sessions on this day with these filters")
    color = None
    if "event_medal" in df.columns:
        medal = pd.to_numeric(df["event_medal"], errors="coerce").fillna(0)
        df = df.assign(session=medal.gt(0).map({True: "Medal session", False: "Other"}))
        color = "session"
    hover = [c for c in ("event", "phase", "venue") if c in df.columns]
    fig = px.timeline(df, x_start="start", x_end="end", y="discipline", color=color,
                      hover_data=hover, title=f"Schedule for {day} (Paris time)",
                      height=max(400, 24 * df["discipline"].nunique() + 150))
    fig.update_yaxes(autorange="reversed", title=None)
    return fig


def _venue_map(df: pd.DataFrame):
    if df.empty or not {"lat", "lon"}.issubset(df.columns) or df["lat"].isna().all():
        return px.scatter(title="No venue locations for this selection")
    name = "venue_name" if "venue_name" in df.columns else "venue"
    venues = (df.dropna(subset=["lat", "lon"])
              .assign(label=lambda d: d[name].fillna(d["venue"]))
              .groupby(["label", "lat", "lon"], as_index=False)
              .agg(sessions=("discipline", "size"),
                   sports=("discipline", lambda s: ", ".join(sorted(s.unique())))))
    fig = px.scatter_map(venues, lat="lat", lon="lon", size="sessions", size_max=25,
                         hover_name="label",
                         hover_data={"sports": True, "sessions": True, "lat": False, "lon": False},
                         center={"lat": 48.8566, "lon": 2.3522}, zoom=10, height=550,
                         map_style="open-street-map")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig


def _update(day, nocs, sports, medal_types):
    df = _sessions(nocs, sports, medal_types)
    return _gantt(df, day), _venue_map(df)


def build(filters: dict) -> None:
    """Daily Gantt timeline and venue map."""
    gr.HTML('<div class="paris-section-head"><h2 class="paris-section-title">Arena &amp; Schedule</h2></div>')
    everything = _sessions([], [], [])
    days = sorted(everything["day"].unique()) if not everything.empty else []
    default = "2024-07-27" if "2024-07-27" in days else (days[0] if days else None)
    day = gr.Dropdown(choices=days, value=default, label="Day")
    timeline = gr.Plot()
    gr.Markdown("### Competition venues\nThe map shows all days. Zoom out to see venues outside Paris.")
    venues = gr.Plot()

    inputs = [day, filters["noc"], filters["sport"], filters["medal"]]
    for comp in inputs:
        comp.change(_update, inputs, [timeline, venues])
    if Context.root_block is not None:
        Context.root_block.load(_update, inputs, [timeline, venues])