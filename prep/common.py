"""Shared loading and cleaning for both models."""
import ast
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from prep.continents import NEUTRAL, add_continent

GAMES_START = pd.Timestamp("2024-07-26")


def parse_list(value):
    """Turn a string such as "['a', 'b']" into a list."""
    if not isinstance(value, str):
        return []
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):  # some rows have unquoted items
        return [v.strip(" '\"") for v in value.strip("[]").split(",") if v.strip()]


def load(data_dir, name):
    return pd.read_csv(Path(data_dir) / f"{name}.csv", dtype={"code": str})


def continent_map(data_dir, extra_codes=None) -> dict[str, str]:
    """Build NOC code -> Continent_7 mapping via prep.continents (never missing)."""
    nocs = load(data_dir, "nocs")
    if extra_codes is not None:
        missing = sorted({str(c) for c in extra_codes if pd.notna(c)} - set(nocs["code"].dropna()))
        if missing:
            nocs = pd.concat([nocs, pd.DataFrame({"code": missing})], ignore_index=True)
    mapped = add_continent(nocs)
    return dict(zip(mapped["code"], mapped["continent"]))


def load_athletes(data_dir):
    a = load(data_dir, "athletes")
    a = a[a["function"] == "Athlete"].drop_duplicates("code").copy()
    # 0 means "unknown" in this dataset
    a["height"] = a["height"].where(a["height"] > 0)
    a["age"] = (GAMES_START - pd.to_datetime(a["birth_date"], errors="coerce")).dt.days / 365.25
    cmap = continent_map(data_dir, extra_codes=a["country_code"])
    a["continent"] = a["country_code"].map(cmap).fillna(NEUTRAL)
    a["delegation_size"] = a.groupby("country_code")["code"].transform("size")
    return a
