# Owner: M4 | Provides: clean_schedule(schedules, venues) -> pd.DataFrame
import unicodedata

import numpy as np
import pandas as pd

from config import ASSETS_DIR


def _plain(text) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return text.lower().replace("-", " ")


def clean_schedule(
    schedules: pd.DataFrame, venues: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Drop ceremonies and attach venue_name, lat, lon from assets/venues_geo.csv."""
    df = schedules.copy()
    for col in ("discipline", "venue"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    df = df[~df["discipline"].str.contains("Ceremon", case=False, na=False)].copy()
    df["venue_name"] = df["venue"]
    df["lat"], df["lon"] = np.nan, np.nan

    path = ASSETS_DIR / "venues_geo.csv"
    if path.exists():
        geo = pd.read_csv(path)
        for name in df["venue"].dropna().unique():
            # first matching keyword wins, so file order matters
            hit = next((r for r in geo.itertuples() if r.keyword in _plain(name)), None)
            if hit:
                df.loc[df["venue"] == name, ["lat", "lon"]] = [hit.lat, hit.lon]
    return df
