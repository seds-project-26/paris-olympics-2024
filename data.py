# Data contract shared by all tabs, prep modules, and training pipelines.
import functools
from pathlib import Path

import pandas as pd

from config import DATASET_DIR
from prep.athletes import clean_athletes
from prep.continents import add_continent
from prep.medals import dedupe_medals
from prep.schedule import clean_schedule

# TODO(verify): confirm exact medal_type strings against medallists.csv.
MEDAL_TYPES = ["Gold Medal", "Silver Medal", "Bronze Medal"]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@functools.lru_cache(maxsize=1)
def get_data() -> dict[str, pd.DataFrame]:
    """Load CSVs from DATASET_DIR once, run prep/* functions, and return canonical tables.

    Guaranteed keys (stubs may pass through raw columns until prep/* owners implement):
    - "athletes": one row per athlete (code, name, gender, country_code, height_cm,
      weight_kg, age at 2024-07-26, disc_list, coach, + raw text columns)
    - "athlete_disc": athletes exploded on disc_list, column "discipline"
    - "medals": one row per medal after deduplication (discipline, event, medal_type,
      country_code, continent)
    - "medals_total": official table from medals_total.csv
    - "nocs": code, country name, continent
    - "events": events.csv
    - "schedule": schedules.csv without ceremony rows + venue_name, lat, lon when available
    """
    athletes = clean_athletes(_read_csv(DATASET_DIR / "athletes.csv"))
    nocs = add_continent(_read_csv(DATASET_DIR / "nocs.csv"))
    medals = dedupe_medals(_read_csv(DATASET_DIR / "medallists.csv"))
    medals_total = _read_csv(DATASET_DIR / "medals_total.csv")
    events = _read_csv(DATASET_DIR / "events.csv")
    schedule = clean_schedule(
        _read_csv(DATASET_DIR / "schedules.csv"),
        _read_csv(DATASET_DIR / "venues.csv"),
    )

    if not athletes.empty and "disc_list" in athletes.columns:
        athlete_disc = athletes.explode("disc_list").rename(
            columns={"disc_list": "discipline"}
        )
    else:
        athlete_disc = pd.DataFrame(columns=["discipline", "country_code"])

    if "continent" not in medals.columns:
        if not medals.empty and not nocs.empty and {"code", "continent"}.issubset(nocs.columns):
            noc_map = nocs.set_index("code")["continent"]
            medals = medals.assign(continent=medals["country_code"].map(noc_map))
        else:
            medals = medals.assign(continent=pd.Series(dtype="object"))

    return {
        "athletes": athletes,
        "athlete_disc": athlete_disc,
        "medals": medals,
        "medals_total": medals_total,
        "nocs": nocs,
        "events": events,
        "schedule": schedule,
    }


def apply_filters(
    data: dict[str, pd.DataFrame],
    nocs: list[str] | None,
    sports: list[str] | None,
    medal_types: list[str] | None,
) -> dict[str, pd.DataFrame]:
    """Return a filtered shallow copy of data. Empty/None list means no filter.

    - nocs -> country_code (and nocs.code)
    - sports -> discipline (sport == discipline)
    - medal_types -> medal_type, applied ONLY to 'medals'
      (TODO(verify): team confirms medal_types applies only to 'medals').
    """
    filtered = dict(data)
    noc_set = set(nocs or [])
    sport_set = set(sports or [])
    medal_set = set(medal_types or [])

    for key, df in filtered.items():
        out = df
        if noc_set:
            if "country_code" in out.columns:
                out = out[out["country_code"].isin(noc_set)]
            elif key == "nocs" and "code" in out.columns:
                out = out[out["code"].isin(noc_set)]
        if sport_set and "discipline" in out.columns:
            out = out[out["discipline"].isin(sport_set)]
        if medal_set and key == "medals" and "medal_type" in out.columns:
            out = out[out["medal_type"].isin(medal_set)]
        filtered[key] = out

    return filtered


def filter_options(data: dict[str, pd.DataFrame]) -> tuple[list[str], list[str]]:
    """Return (noc_choices, sport_choices) sorted for dropdowns."""
    noc_choices: list[str] = []
    for table_key, col in (("nocs", "code"), ("athletes", "country_code"), ("medals", "country_code")):
        df = data.get(table_key, pd.DataFrame())
        if not df.empty and col in df.columns:
            vals = sorted(df[col].dropna().astype(str).unique().tolist())
            if vals:
                noc_choices = vals
                break

    sport_choices: list[str] = []
    for table_key in ("athlete_disc", "events", "medals", "schedule"):
        df = data.get(table_key, pd.DataFrame())
        if not df.empty and "discipline" in df.columns:
            vals = sorted(df["discipline"].dropna().astype(str).unique().tolist())
            if vals:
                sport_choices = vals
                break

    return noc_choices, sport_choices
