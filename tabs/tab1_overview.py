# Owner: M3 | Provides: build(filters: dict) -> None for the Overview tab.
import html

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from gradio.context import Context

import data


def _build_kpi_html(filtered: dict[str, pd.DataFrame], sports: list[str] | None) -> str:
    athletes = filtered["athletes"]
    medals = filtered["medals"]
    schedule = filtered["schedule"]
    events = filtered["events"]
    nocs = filtered["nocs"]

    noc_count = (
        int(athletes["country_code"].dropna().nunique())
        if not athletes.empty and "country_code" in athletes.columns
        else int(len(nocs))
    )
    disc_source = schedule if not schedule.empty and "discipline" in schedule.columns else medals
    disc_count = (
        int(disc_source["discipline"].dropna().nunique())
        if not disc_source.empty and "discipline" in disc_source.columns
        else 0
    )
    if sports and not schedule.empty and "event" in schedule.columns:
        events_count = int(schedule["event"].dropna().nunique())
    else:
        events_count = int(len(events))
    athletes_count = int(len(athletes))
    medals_count = int(len(medals))

    cards = [
        ("kpi-blue", "NOCs", f"{noc_count:,}", "NOC"),
        ("kpi-gold", "Disciplines", f"{disc_count:,}", "45"),
        ("kpi-black", "Events", f"{events_count:,}", "EVT"),
        ("kpi-green", "Athletes", f"{athletes_count:,}", "ATH"),
        ("kpi-red", "Medals / Rows", f"{medals_count:,}", "MED"),
    ]
    tiles = "".join(
        f'<div class="kpi-card {cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{val}</div>'
        f'<div class="kpi-watermark">{wm}</div>'
        f"</div>"
        for cls, label, val, wm in cards
    )
    return (
        '<div class="paris-section-head">'
        '<h2 class="paris-section-title">By The Numbers</h2>'
        '<span class="paris-section-tag">Live Filtered Snapshot</span>'
        "</div>"
        f'<div class="kpi-grid">{tiles}</div>'
    )


def _build_navy_band_html(
    filtered: dict[str, pd.DataFrame],
    sports: list[str] | None,
    medal_types: list[str] | None,
) -> str:
    medals = filtered["medals"]
    medals_total = filtered["medals_total"]

    # Top 5 NOCs: use official medals_total when no sport/medal_type filter is active.
    rows_html = ""
    if not sports and not medal_types and not medals_total.empty:
        top = medals_total.head(5)
        for idx, (_, r) in enumerate(top.iterrows(), start=1):
            country = html.escape(str(r.get("country") or r.get("country_code") or ""))
            g = int(r.get("Gold Medal", 0))
            s = int(r.get("Silver Medal", 0))
            b = int(r.get("Bronze Medal", 0))
            t = int(r.get("Total", g + s + b))
            rows_html += (
                f'<div class="medal-table-row">'
                f"<span>{idx}</span>"
                f"<span><strong>{country}</strong></span>"
                f"<span>{g}</span><span>{s}</span><span>{b}</span>"
                f"<span><strong>{t}</strong></span>"
                f"</div>"
            )
    elif not medals.empty and {"country_code", "medal_type"}.issubset(medals.columns):
        piv = (
            medals.assign(n=1)
            .pivot_table(index="country_code", columns="medal_type", values="n", aggfunc="sum", fill_value=0)
        )
        for col in ("Gold Medal", "Silver Medal", "Bronze Medal"):
            if col not in piv.columns:
                piv[col] = 0
        piv["Total"] = piv["Gold Medal"] + piv["Silver Medal"] + piv["Bronze Medal"]
        piv = piv.sort_values(["Gold Medal", "Silver Medal", "Bronze Medal", "Total"], ascending=False).head(5)
        for idx, (code, r) in enumerate(piv.iterrows(), start=1):
            rows_html += (
                f'<div class="medal-table-row">'
                f"<span>{idx}</span>"
                f"<span><strong>{html.escape(str(code))}</strong></span>"
                f'<span>{int(r["Gold Medal"])}</span>'
                f'<span>{int(r["Silver Medal"])}</span>'
                f'<span>{int(r["Bronze Medal"])}</span>'
                f'<span><strong>{int(r["Total"])}</strong></span>'
                f"</div>"
            )
    if not rows_html:
        rows_html = '<div class="medal-table-row"><span>—</span><span>No matching medal rows</span><span>0</span><span>0</span><span>0</span><span>0</span></div>'

    # Results by Sport pills
    sport_source = medals if not medals.empty and "discipline" in medals.columns else filtered["schedule"]
    sport_pills = ""
    if not sport_source.empty and "discipline" in sport_source.columns:
        counts = sport_source["discipline"].dropna().value_counts().head(6)
        for disc, cnt in counts.items():
            sport_pills += (
                f'<div class="sport-pill-item">'
                f"<span>{html.escape(str(disc))}</span>"
                f'<span class="sport-pill-count">{int(cnt):,}</span>'
                f"</div>"
            )
    if not sport_pills:
        sport_pills = '<div class="sport-pill-item"><span>No matching disciplines</span><span class="sport-pill-count">0</span></div>'

    return f"""
    <div class="navy-band">
      <div class="navy-band-grid">
        <div>
          <h3 class="navy-col-title">Medals · Top Delegations</h3>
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
          <h3 class="navy-col-title">Results By Sport</h3>
          {sport_pills}
        </div>
      </div>
    </div>
    """


def _build_donut(medals: pd.DataFrame) -> go.Figure:
    color_map = {
        "Gold Medal": "#D4AF37",
        "Silver Medal": "#B8C0CC",
        "Bronze Medal": "#CD7F32",
    }
    if not medals.empty and "medal_type" in medals.columns:
        counts = medals["medal_type"].dropna().value_counts()
    else:
        counts = pd.Series(dtype="int64")

    if not counts.empty:
        labels = counts.index.tolist()
        colors = [color_map.get(lbl, "#0081C8") for lbl in labels]
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=counts.values.tolist(),
                    hole=0.58,
                    marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
                )
            ]
        )
        fig.update_layout(
            title="Medal Distribution by Tier",
            font=dict(family="Olympic Sans, sans-serif", color="#111827"),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            margin=dict(t=46, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
    else:
        fig = go.Figure()
        fig.update_layout(
            title="Medal Distribution (no matching rows)",
            font=dict(family="Olympic Sans, sans-serif", color="#4b5563"),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            margin=dict(t=46, b=20, l=20, r=20),
        )
    return fig


def _render_overview(nocs, sports, medal_types):
    filtered = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    kpi_html = _build_kpi_html(filtered, sports)
    navy_html = _build_navy_band_html(filtered, sports, medal_types)
    donut_fig = _build_donut(filtered["medals"])
    return kpi_html, navy_html, donut_fig


def build(filters: dict) -> None:
    """Build Overview tab: Paris 2024 KPI strip, navy medals band, and medal donut."""
    kpi_strip = gr.HTML()
    navy_band = gr.HTML()
    with gr.Group(elem_classes=["paris-card"]):
        medal_donut = gr.Plot(label="Medal Breakdown")

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    outputs = [kpi_strip, navy_band, medal_donut]
    for comp in inputs:
        comp.change(fn=_render_overview, inputs=inputs, outputs=outputs)
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_overview, inputs=inputs, outputs=outputs)
