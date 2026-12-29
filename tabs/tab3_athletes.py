# Owner: M4 | Provides: build(filters: dict) -> None for the Athletes tab.
import html
import json
import re
import unicodedata
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import time
import gradio as gr
import pandas as pd
import plotly.express as px
from gradio.context import Context

import data

_PAGES: dict[str, tuple] = {}  # only successful lookups are cached
_BODY: dict[str, tuple] = {}
GENDER_COLORS = {"Female": "#ee334e", "Male": "#0081c8"}
# Wikidata unit id -> factor to centimetres or kilograms
_HEIGHT_UNITS = {"Q174728": 1, "Q11573": 100}
_WEIGHT_UNITS = {"Q11570": 1, "Q100995": 0.4536}


def _get_json(base: str, params: dict) -> dict:
    request = Request(f"{base}?{urlencode(params)}",
                      headers={"User-Agent": "ESI-student-project/1.0"})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=8) as response:
                return json.load(response)
        except OSError as error:
            print(f"Wikimedia request failed (try {attempt + 1}): {error}")
            if attempt == 1:
                raise
            time.sleep(1)

def _quantity(claims: list, units: dict):
    """Best Wikidata value, converted; preferred rank first."""
    for claim in sorted(claims, key=lambda c: c.get("rank") != "preferred"):
        if claim.get("rank") == "deprecated":
            continue
        value = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {})
        factor = units.get(value.get("unit", "").rsplit("/", 1)[-1])
        if factor:
            return round(float(value["amount"]) * factor)
    return None


def _body(item: str):
    """(height_cm, weight_kg) from a Wikidata item; either may be None."""
    if item in _BODY:
        return _BODY[item]
    try:
        reply = _get_json("https://www.wikidata.org/w/api.php",
                          {"action": "wbgetentities", "ids": item, "props": "claims", "format": "json"})
        claims = reply["entities"][item]["claims"]
    except (OSError, ValueError, KeyError):
        return None, None
    _BODY[item] = (_quantity(claims.get("P2048", []), _HEIGHT_UNITS),
                   _quantity(claims.get("P2067", []), _WEIGHT_UNITS))
    return _BODY[item]


def _words(text: str) -> set:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return set(re.findall(r"[a-z]+", re.sub(r"\(.*?\)", "", plain)))


def _wiki(name: str, sport: str):
    """(thumbnail url, Wikidata id), or (None, None) without a confident match."""
    if name in _PAGES:
        return _PAGES[name]
    try:
        reply = _get_json("https://en.wikipedia.org/w/api.php", {
            "action": "query", "format": "json", "generator": "search",
            "gsrsearch": f"{name} {sport}", "gsrlimit": 1,
            "prop": "pageimages|description|pageprops", "piprop": "thumbnail", "pithumbsize": 300})
        for page in reply.get("query", {}).get("pages", {}).values():
            title, wanted = _words(page["title"]), _words(name)
            about = page.get("description", "").lower()
            if (title <= wanted or wanted <= title) and ("born" in about or "olymp" in about):
                _PAGES[name] = (page.get("thumbnail", {}).get("source"),
                                page.get("pageprops", {}).get("wikibase_item"))
                return _PAGES[name]
    except (OSError, ValueError):
        pass
    return None, None


def _filtered(nocs, sports, medal_types) -> pd.DataFrame:
    tables = data.apply_filters(data.get_data(), nocs, sports, medal_types)
    athletes = tables["athletes"]
    if sports:  # "athletes" has no discipline column, so go through "athlete_disc"
        athletes = athletes[athletes["code"].isin(tables["athlete_disc"]["code"])]
    return athletes


def _text(value, unit="") -> str:
    if isinstance(value, list):
        value = ", ".join(value)
    if value is None or pd.isna(value) or value == "":
        return "Not available"
    return html.escape(re.sub(r"<[^>]+>", " ", f"{value}{unit}"))


def _card(code) -> str:
    if code is None:
        return '<div class="paris-card"><p>Search for an athlete, then pick one from the list.</p></div>'
    athletes = data.get_data()["athletes"]
    a = athletes[athletes["code"] == code].iloc[0]
    name = str(a.get("name_tv") or a["name"])
    sports = a["disc_list"] if isinstance(a["disc_list"], list) else []

    coach_label, coach = "Coach", a.get("coach")
    if not isinstance(coach, str):
        path = data.DATASET_DIR / "coaches.csv"
        if path.exists():
            c = pd.read_csv(path)
            team = c[(c["country_code"] == a["country_code"]) & c["disciplines"].isin(sports)]
            coach_label, coach = "National team coaches", ", ".join(team["name"].head(4))

    box = "width:140px;height:170px;border-radius:10px;flex:none;"
    url, item = _wiki(name, sports[0] if sports else "")
    height, weight = _text(a["height_cm"], " cm"), _text(a["weight_kg"], " kg")
    if item and (pd.isna(a["height_cm"]) or pd.isna(a["weight_kg"])):
        web_height, web_weight = _body(item)
        if pd.isna(a["height_cm"]) and web_height:
            height = f"{web_height} cm (Wikidata)"
        if pd.isna(a["weight_kg"]) and web_weight:
            weight = f"{web_weight} kg (Wikidata)"
    initials = html.escape("".join(w[0] for w in name.split()[:2]))
    picture = (f'<img src="{html.escape(url)}" alt="{html.escape(name)}" style="{box}object-fit:cover">'
               if url else
               f'<div style="{box}display:flex;align-items:center;justify-content:center;'
               f'font-size:44px;background:#eff6ff;color:#0081c8">{initials}</div>')
    rows = [("NOC", _text(a["country_code"])),
            ("Height", height), ("Weight", weight),
            (coach_label, _text(coach)), ("Disciplines", _text(sports))]
    body = "".join(f"<p><strong>{k}:</strong> {v}</p>" for k, v in rows)
    credit = "<p><small>Photo: Wikimedia / Wikipedia</small></p>" if url else ""
    return (f'<div class="paris-card" style="display:flex;gap:20px;flex-wrap:wrap">{picture}'
            f"<div><h3>{html.escape(name)}</h3>{body}{credit}</div></div>")


def _search(query, nocs, sports, medal_types):
    df = _filtered(nocs, sports, medal_types)
    for word in (query or "").split():
        df = df[df["name"].str.contains(word, case=False, regex=False, na=False)]
    choices = [(f"{r.name} ({r.country_code})", int(r.code)) for r in df.head(50).itertuples(index=False)]
    return gr.update(choices=choices, value=None), _card(None)


def _charts(kind, nocs, sports, medal_types):
    df = _filtered(nocs, sports, medal_types)
    long = df.explode("disc_list").dropna(subset=["age", "disc_list"])
    if sports:
        long = long[long["disc_list"].isin(sports)]
    if long.empty:
        empty = px.scatter(title="No athletes match these filters")
        return empty, empty
    long = long[long["disc_list"].isin(long["disc_list"].value_counts().head(10).index)]
    labels = {"disc_list": "Sport", "age": "Age"}
    if kind == "Violin":
        ages = px.violin(long, x="disc_list", y="age", color="gender", box=True, labels=labels,
                         color_discrete_map=GENDER_COLORS)
    else:
        ages = px.box(long, x="disc_list", y="age", color="gender", labels=labels,
                      color_discrete_map=GENDER_COLORS)
    ages.update_layout(title="Age by sport (10 largest)")
    gender = px.pie(df, names="gender", color="gender", hole=0.45,
                    color_discrete_map=GENDER_COLORS, title=f"Gender split ({len(df):,} athletes)")
    return ages, gender


def build(filters: dict) -> None:
    """Athlete search, profile card, age and gender charts."""
    gr.HTML('<div class="paris-section-head"><h2 class="paris-section-title">Athletes</h2></div>')
    with gr.Row():
        query = gr.Textbox(label="Search athlete by name", placeholder="e.g. Marchand")
        pick = gr.Dropdown(label="Matches (first 50)", choices=[], value=None)
    card = gr.HTML(_card(None))
    kind = gr.Radio(["Violin", "Box"], value="Violin", label="Age plot type")
    ages = gr.Plot()
    gender = gr.Plot()

    inputs = [filters["noc"], filters["sport"], filters["medal"]]
    query.change(_search, [query, *inputs], [pick, card])
    pick.change(_card, pick, card)
    kind.change(_charts, [kind, *inputs], [ages, gender])
    for comp in inputs:
        comp.change(_search, [query, *inputs], [pick, card])
        comp.change(_charts, [kind, *inputs], [ages, gender])
    if Context.root_block is not None:
        Context.root_block.load(_charts, [kind, *inputs], [ages, gender])
