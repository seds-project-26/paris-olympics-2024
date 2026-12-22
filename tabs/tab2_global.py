# Owner: M3 | Provides: build(filters: dict) -> None for the Global Standings tab.
import html
import math

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from gradio.context import Context

import data
from tabs.tab1_overview import (
    MEDAL_COLORS,
    TOP_N,
    empty_figure,
    resize_on_select,
    standings,
    style_figure,
    team_names,
)

BY_COUNTRY, BY_CONTINENT = "Countries", "Continents"
MAP_SCALE = [[0, "#cfe6f5"], [0.5, "#4a9fd4"], [1, "#0b3a5e"]]
CONTINENT_COLORS = {
    "Europe": "#257de0",
    "Asia": "#f47230",
    "North America": "#00b894",
    "Oceania": "#f2a600",
    "South America": "#ee7fac",
    "Africa": "#008a17",
}
OTHER_COLOR = "#8a93a3"  # Neutral / Refugee


def _build_header(medals: pd.DataFrame, table: pd.DataFrame) -> str:
    continents = medals["continent"].value_counts()
    leader = (
        f'<div class="paris-stat-chip"><strong>{continents.iloc[0] / len(medals):.0%}</strong> '
        f"won by {html.escape(str(continents.index[0]))}</div>"
        if len(medals)
        else ""
    )
    return f"""
    <div class="paris-section-head">
      <h2 class="paris-section-title">Global Standings</h2>
      <span class="paris-section-tag">Team medals count once</span>
    </div>
    <div class="paris-stat-row" style="margin:0 0 14px 0;">
      <div class="paris-stat-chip"><strong>{len(medals):,}</strong> medals</div>
      <div class="paris-stat-chip"><strong>{len(table):,}</strong> delegations with a medal</div>
      {leader}
    </div>
    """


def _build_map(table: pd.DataFrame) -> go.Figure:
    title = "Medals by Country"
    iso3 = data.get_data()["nocs"].set_index("code")["iso3"]
    names = team_names()
    table = table.assign(iso3=table.index.map(iso3), name=table.index.map(names))
    drawn = table.dropna(subset=["iso3"])
    unmapped = table[table["iso3"].isna()]
    if table.empty:
        return empty_figure(title, 540)

    top = max(int(drawn["Total"].max()), 2) if len(drawn) else 2
    ticks = [n for n in (1, 2, 5, 10, 20, 50, 100) if n < top * 0.7] + [top]
    fig = go.Figure(
        go.Choropleth(
            locations=drawn["iso3"],
            z=drawn["Total"].map(math.log10),  # log color: 1 to 126 medals per country
            zmin=0,
            zmax=math.log10(top),
            colorscale=MAP_SCALE,
            marker=dict(line=dict(color="#ffffff", width=0.5)),
            customdata=drawn[["name", *data.MEDAL_TYPES, "Total"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Gold %{customdata[1]} · Silver %{customdata[2]}"
                " · Bronze %{customdata[3]}<br>Total %{customdata[4]}<extra></extra>"
            ),
            colorbar=dict(
                title=dict(text="Medals"),
                tickvals=[math.log10(n) for n in ticks],
                ticktext=[str(n) for n in ticks],
                thickness=12,
                len=0.7,
                outlinewidth=0,
            ),
        )
    )
    style_figure(fig, title, 540)
    fig.update_geos(
        projection_type="natural earth",
        resolution=50,  # detailed enough to include the small islands
        lataxis_range=[-58, 85],
        showframe=False,
        showcoastlines=False,
        showcountries=True,
        countrycolor="#ffffff",
        countrywidth=0.5,
        showland=True,
        landcolor="#e5e7eb",
        bgcolor="#ffffff",
    )
    # dragmode off: otherwise the mouse wheel zooms the map instead of scrolling the page.
    fig.update_layout(margin=dict(t=56, b=40, l=8, r=8), dragmode=False)
    note = "Grey: no medal with these filters. Small islands are listed in the full medal table."
    if len(unmapped):
        teams = ", ".join(f"{row['name']} {row['Total']}" for _, row in unmapped.iterrows())
        note += f" Not on the map: {teams}."
    fig.add_annotation(
        text=note, x=0.01, y=-0.05, xref="paper", yref="paper", xanchor="left",
        showarrow=False, font=dict(size=12, color="#4b5563"),
    )
    return fig


def _build_hierarchy(medals: pd.DataFrame) -> go.Figure:
    """Treemap Continent -> Country -> Sport -> Medal; click a box to open it."""
    title = "Medal Hierarchy: Continent → Country → Sport → Medal"
    if medals.empty:
        return empty_figure(title, 600)
    names = team_names()
    levels = ["continent", "country_code", "discipline", "medal_type"]
    ids, labels, parents, values, colors = ["all"], ["All medals"], [""], [len(medals)], ["#f4f5f7"]
    for depth in range(1, len(levels) + 1):
        for path, count in medals.groupby(levels[:depth]).size().items():
            path = path if isinstance(path, tuple) else (path,)
            ids.append("/".join(path))
            parents.append("/".join(path[:-1]) or "all")
            labels.append(names.get(path[-1], path[-1]) if depth == 2 else path[-1])
            values.append(int(count))
            colors.append(
                MEDAL_COLORS[path[-1]] if depth == 4
                else CONTINENT_COLORS.get(path[0], OTHER_COLOR)
            )
    fig = go.Figure(
        go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            maxdepth=3 if medals["country_code"].nunique() > 3 else 4,  # 4 also shows sports
            marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
            tiling=dict(pad=2),
            texttemplate="%{label}<br><b>%{value}</b>",
            hovertemplate="<b>%{label}</b><br>%{value} medals<br>%{percentParent:.1%} of %{parent}<extra></extra>",
            pathbar=dict(visible=True, thickness=26),
        )
    )
    style_figure(fig, title, 600)
    fig.update_layout(
        margin=dict(t=88, b=12, l=12, r=12),
        uniformtext=dict(minsize=10, mode="hide"),  # hide labels too small to read
    )
    return fig


def _build_comparison(medals: pd.DataFrame, nocs, compare_by: str) -> go.Figure:
    by_continent = compare_by == BY_CONTINENT
    title = f"Gold, Silver and Bronze: {'Continents' if by_continent else 'Countries'} Side by Side"
    if medals.empty:
        return empty_figure(title, 440)
    table = standings(medals, "continent" if by_continent else "country_code")
    if nocs and not by_continent:  # keep selected countries visible even with 0 medals
        missing = [code for code in nocs if code not in table.index]
        table = table.reindex([*table.index, *missing], fill_value=0)
    table = table.head(TOP_N)
    names = team_names()
    labels = [names.get(key, key) for key in table.index]
    shown = [medal for medal in data.MEDAL_TYPES if medals["medal_type"].eq(medal).any()]
    fig = go.Figure()
    for medal in shown:
        name = medal.removesuffix(" Medal")
        fig.add_bar(
            x=labels,
            y=table[medal],
            name=name,
            marker=dict(color=MEDAL_COLORS[medal], line=dict(color="#ffffff", width=1)),
            text=table[medal],
            textposition="outside",
            textangle=0,
            cliponaxis=False,
            hovertemplate="%{x}: %{y} " + name.lower() + "<extra></extra>",
        )
    style_figure(fig, title, 440)
    fig.update_layout(
        barmode="group",
        bargap=0.3 if len(table) > 4 else 0.6,
        showlegend=True,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
        margin=dict(t=84, b=24, l=16, r=16),
    )
    fig.update_yaxes(gridcolor="#e5e7eb", zeroline=False, rangemode="tozero", tickformat=",d")
    if table[shown].to_numpy().max() < 6:
        fig.update_yaxes(dtick=1)
    fig.update_xaxes(automargin=True)
    return fig


def _build_table(table: pd.DataFrame) -> pd.DataFrame:
    names = team_names()
    continent = data.get_data()["nocs"].set_index("code")["continent"]
    out = table.assign(
        Country=table.index.map(names).astype(object),
        Continent=table.index.map(continent).astype(object),
    )
    out = out[["rank", "Country", "Continent", *data.MEDAL_TYPES, "Total"]]
    return out.rename(columns={"rank": "Rank"} | {m: m.removesuffix(" Medal") for m in data.MEDAL_TYPES})


def _filtered_medals(nocs, sports, medal_types) -> pd.DataFrame:
    return data.apply_filters(data.get_data(), nocs, sports, medal_types)["medals"]


def _render_global(nocs, sports, medal_types, compare_by):
    medals = _filtered_medals(nocs, sports, medal_types)
    table = standings(medals)
    return (
        _build_header(medals, table),
        _build_map(table),
        _build_hierarchy(medals),
        _build_comparison(medals, nocs, compare_by),
        _build_table(table),
    )


def _render_comparison(nocs, sports, medal_types, compare_by):
    return _build_comparison(_filtered_medals(nocs, sports, medal_types), nocs, compare_by)


def build(filters: dict) -> None:
    """Build Global tab: medal map, medal hierarchy, grouped comparison and full table."""
    resize_on_select()
    header = gr.HTML()
    with gr.Column(elem_classes=["paris-card"]):
        world_map = gr.Plot(show_label=False)
    with gr.Column(elem_classes=["paris-card"]):
        hierarchy = gr.Plot(show_label=False)
    with gr.Column(elem_classes=["paris-card"]):
        compare_by = gr.Radio([BY_COUNTRY, BY_CONTINENT], value=BY_COUNTRY, label="Compare")
        comparison = gr.Plot(show_label=False)
    with gr.Accordion("Full medal table", open=False):
        gr.Markdown(
            "Counted from the medallist list: 1,044 medals. The dataset's medals_total.csv says "
            "1,043 because it leaves out Indonesia's bronze in badminton women's singles."
        )
        full_table = gr.Dataframe(interactive=False, show_label=False)

    global_inputs = [filters["noc"], filters["sport"], filters["medal"]]
    inputs = [*global_inputs, compare_by]
    outputs = [header, world_map, hierarchy, comparison, full_table]
    for comp in global_inputs:
        comp.change(fn=_render_global, inputs=inputs, outputs=outputs)
    compare_by.change(fn=_render_comparison, inputs=inputs, outputs=[comparison])
    if Context.root_block is not None:
        Context.root_block.load(fn=_render_global, inputs=inputs, outputs=outputs)
