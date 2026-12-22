# Owner: M3 | Provides: build(filters: dict) -> None for the Overview tab.
import functools
import html

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from gradio.context import Context

import data

# Shared with tab2_global.py: same medal colors, names and chart style in both tabs.
MEDAL_COLORS = {
    "Gold Medal": "#D4AF37",
    "Silver Medal": "#B8C0CC",
    "Bronze Medal": "#CD7F32",
}
TEAM_NAMES = {"AIN": "Neutral Athletes (AIN)", "EOR": "Refugee Team (EOR)"}
TOP_N = 10


def style_figure(fig: go.Figure, title: str, height: int) -> go.Figure:
    """Apply the Paris 2024 chart style."""
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=17)),
        font=dict(family="Olympic Sans, sans-serif", color="#111827", size=13),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=height,
        margin=dict(t=56, b=24, l=16, r=16),
        hoverlabel=dict(bgcolor="#111827", font=dict(color="#ffffff")),
    )
    return fig


def empty_figure(title: str, height: int) -> go.Figure:
    """Chart placeholder when the filters match no medal."""
    fig = style_figure(go.Figure(), title, height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        text="No medals match these filters",
        x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        font=dict(size=15, color="#4b5563"),
    )
    return fig


def resize_on_select() -> None:
    """Refit charts when the enclosing tab is opened.

    Plotly uses a fixed default width for charts updated while their tab is hidden.
    Call inside build(), which runs within the gr.Tab block.
    """
    if isinstance(Context.block, gr.Tab):
        Context.block.select(
            fn=None,
            js="() => { setTimeout(() => window.dispatchEvent(new Event('resize')), 100); }",
        )


def team_names() -> dict[str, str]:
    """NOC code -> display name."""
    nocs = data.get_data()["nocs"]
    return {**dict(zip(nocs["code"], nocs["country"])), **TEAM_NAMES}


def standings(medals: pd.DataFrame, by: str = "country_code") -> pd.DataFrame:
    """Medal counts per `by`, in Olympic order (gold, then silver, then bronze).

    Tied rows share the same 'rank'.
    """
    table = (
        medals.groupby([by, "medal_type"]).size().unstack(fill_value=0)
        .reindex(columns=data.MEDAL_TYPES, fill_value=0)
        .astype(int)
    )
    table["Total"] = table.sum(axis=1)
    table = table.sort_index().sort_values(data.MEDAL_TYPES, ascending=False, kind="stable")
    tied = table.duplicated(data.MEDAL_TYPES)
    table["rank"] = pd.Series(range(1, len(table) + 1), index=table.index).mask(tied).ffill().astype(int)
    return table


def _parse_list(values: pd.Series) -> pd.Series:
    """Parse "['A', 'B']" strings, including the malformed unquoted "[A]" ones."""
    return values.fillna("").str.strip("[]").str.split(r",\s*(?=['\"])", regex=True).map(
        lambda items: [item.strip(" '\"") for item in items if item.strip(" '\"")]
    )


@functools.lru_cache(maxsize=1)
def _entries() -> pd.DataFrame:
    """One row per athlete x discipline x event (code, country_code, discipline, event).

    'athletes' has no discipline column, so the Sport filter needs this table. Uses the
    canonical athlete_disc once M4 fills it, and the raw 'disciplines' text until then.
    """
    tables = data.get_data()
    athlete_disc = tables["athlete_disc"]
    if "code" in athlete_disc.columns and athlete_disc["discipline"].notna().any():
        entries = athlete_disc
    else:
        entries = tables["athletes"]
        raw = entries.get("disciplines", pd.Series("", index=entries.index))
        entries = entries.assign(discipline=_parse_list(raw)).explode("discipline")
    raw = entries.get("events", pd.Series("", index=entries.index))
    entries = entries.assign(event=_parse_list(raw))
    return entries[["code", "country_code", "discipline", "event"]].explode("event")


def _count_kpis(nocs, sports, medals: pd.DataFrame) -> dict[str, int]:
    entries = _entries()
    if nocs:
        entries = entries[entries["country_code"].isin(nocs)]
    if sports:
        entries = entries[entries["discipline"].isin(sports)]

    events = data.get_data()["events"]
    if events.empty:
        event_count = 0
    else:
        if sports:
            events = events[events["sport"].isin(sports)]
        if nocs and entries["event"].isna().all():  # no event names: use their sports
            event_count = int(events["sport"].isin(entries["discipline"]).sum())
        elif nocs:  # only the events these delegations entered (matched by name)
            entered = set(zip(entries["discipline"], entries["event"]))
            event_count = sum(pair in entered for pair in zip(events["sport"], events["event"]))
        else:
            event_count = len(events)

    return {
        "athletes": entries["code"].nunique(),
        "countries": entries["country_code"].nunique(),
        "sports": entries["discipline"].nunique(),
        "medals": len(medals),
        "events": event_count,
    }


def _build_kpi_html(nocs, sports, medals: pd.DataFrame) -> str:
    kpis = _count_kpis(nocs, sports, medals)
    cards = [
        ("kpi-blue", "Total Athletes", kpis["athletes"], "ATH"),
        ("kpi-gold", "Countries", kpis["countries"], "NOC"),
        ("kpi-black", "Sports", kpis["sports"], "SPT"),
        ("kpi-red", "Medals", kpis["medals"], "MED"),
        ("kpi-green", "Events", kpis["events"], "EVT"),
    ]
    tiles = "".join(
        f'<div class="kpi-card {cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value:,}</div>'
        f'<div class="kpi-watermark">{mark}</div>'
        f"</div>"
        for cls, label, value, mark in cards
    )
    return (
        '<div class="paris-section-head">'
        '<h2 class="paris-section-title">By The Numbers</h2>'
        '<span class="paris-section-tag">Medal type filters medals only</span>'
        "</div>"
        f'<div class="kpi-grid">{tiles}</div>'
    )


def _build_donut(medals: pd.DataFrame) -> go.Figure:
    title = "Medal Distribution"
    if medals.empty:
        return empty_figure(title, 440)
    counts = medals["medal_type"].value_counts().reindex(data.MEDAL_TYPES).dropna().astype(int)
    fig = go.Figure(
        go.Pie(
            labels=[name.removesuffix(" Medal") for name in counts.index],
            values=counts.tolist(),
            hole=0.62,
            sort=False,
            direction="clockwise",
            marker=dict(
                colors=[MEDAL_COLORS[name] for name in counts.index],
                line=dict(color="#ffffff", width=2),
            ),
            texttemplate="%{label}<br><b>%{value:,}</b>",
            textposition="outside",
            hovertemplate="%{label}: %{value:,} medals (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b style='font-size:30px'>{counts.sum():,}</b><br>medals",
        x=0.5, y=0.5, showarrow=False,
    )
    style_figure(fig, title, 440)
    fig.update_layout(showlegend=False, margin=dict(t=76, b=48, l=48, r=48))
    return fig


def _build_top10(table: pd.DataFrame) -> go.Figure:
    title = f"Top {TOP_N} Medal Standings"
    if table.empty:
        return empty_figure(title, 440)
    top = table.head(TOP_N)
    names = team_names()
    labels = [names.get(code, code) for code in top.index]
    fig = go.Figure()
    for medal in data.MEDAL_TYPES:
        if top[medal].sum() == 0:
            continue
        fig.add_bar(
            y=labels,
            x=top[medal],
            name=medal.removesuffix(" Medal"),
            orientation="h",
            width=0.062 * len(top),  # same thickness with 1 or 10 rows
            marker=dict(color=MEDAL_COLORS[medal], line=dict(color="#ffffff", width=2)),
            hovertemplate="%{y}: %{x} " + medal.removesuffix(" Medal").lower() + "<extra></extra>",
        )
    fig.add_scatter(  # total at the end of each bar
        y=labels, x=top["Total"], mode="text", text=[f" <b>{n}</b>" for n in top["Total"]],
        textposition="middle right", showlegend=False, hoverinfo="skip", cliponaxis=False,
    )
    style_figure(fig, title, 440)
    fig.update_layout(
        barmode="stack",
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", traceorder="normal"),
        margin=dict(t=76, b=36, l=16, r=36),
    )
    fig.update_yaxes(autorange="reversed", automargin=True, ticksuffix="  ")
    fig.update_xaxes(gridcolor="#e5e7eb", zeroline=False, rangemode="tozero", tickformat=",d")
    if top["Total"].max() < 6:
        fig.update_xaxes(dtick=1)
    return fig


def _build_navy_band_html(medals: pd.DataFrame, table: pd.DataFrame) -> str:
    names = team_names()
    rows_html = "".join(
        f'<div class="medal-table-row">'
        f"<span>{row['rank']}</span>"
        f"<span><strong>{html.escape(str(names.get(code, code)))}</strong></span>"
        f"<span>{row['Gold Medal']}</span><span>{row['Silver Medal']}</span>"
        f"<span>{row['Bronze Medal']}</span><span><strong>{row['Total']}</strong></span>"
        f"</div>"
        for code, row in table.head(TOP_N).iterrows()
    ) or '<div class="medal-table-row"><span>–</span><span>No medals match these filters</span></div>'

    pills = "".join(
        f'<div class="sport-pill-item"><span>{html.escape(str(sport))}</span>'
        f'<span class="sport-pill-count">{count:,}</span></div>'
        for sport, count in medals["discipline"].value_counts().head(TOP_N).items()
    ) or '<div class="sport-pill-item"><span>No medals match these filters</span></div>'

    return f"""
    <div class="navy-band">
      <div class="navy-band-grid">
        <div>
          <h3 class="navy-col-title">Medal Table</h3>
          <div class="medal-table-row medal-table-head">
            <span>#</span><span>Delegation</span>
            <span><span class="medal-dot dot-gold" title="Gold"></span></span>
            <span><span class="medal-dot dot-silver" title="Silver"></span></span>
            <span><span class="medal-dot dot-bronze" title="Bronze"></span></span>
            <span>Total</span>
          </div>
          {rows_html}
        </div>
        <div>
          <h3 class="navy-col-title">Medals By Sport</h3>
          {pills}
        </div>
      </div>
    </div>
    """


def _render_overview(nocs, sports, medal_types):
    medals = data.apply_filters(data.get_data(), nocs, sports, medal_types)["medals"]
    table = standings(medals)
    return (
        _build_kpi_html(nocs, sports, medals),
        _build_donut(medals),
        _build_top10(table),
        _build_navy_band_html(medals, table),
    )


def build(filters: dict) -> None:
    """Build Overview tab: KPI strip, medal donut, top-10 standings and medal table."""
    resize_on_select()
    kpi_strip = gr.HTML()
    with gr.Row():
        with gr.Column(scale=2, min_width=320, elem_classes=["paris-card"]):
            donut = gr.Plot(show_label=False)
        with gr.Column(scale=3, min_width=320, elem_classes=["paris-card"]):
            top10 = gr.Plot(show_label=False)
    navy_band = gr.HTML()

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    outputs = [kpi_strip, donut, top10, navy_band]
    for comp in inputs:
        comp.change(fn=_render_overview, inputs=inputs, outputs=outputs)
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_overview, inputs=inputs, outputs=outputs)
