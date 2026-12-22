# Owner: M3 | Provides: add_continent(nocs) -> pd.DataFrame
import logging

import country_converter as coco
import pandas as pd

NEUTRAL = "Neutral / Refugee"

# Codes country_converter cannot map. Only AIN and EOR competed in Paris 2024;
# the others are historical codes that are also listed in nocs.csv.
CONTINENT_OVERRIDES = {
    "AIN": NEUTRAL,
    "EOR": NEUTRAL,
    "IOA": NEUTRAL,
    "IOP": NEUTRAL,
    "ROT": NEUTRAL,
    "AHO": "North America",
    "COR": "Asia",
    "CIS": "Europe",
    "EUN": "Europe",
    "FRG": "Europe",
    "GDR": "Europe",
    "OAR": "Europe",
    "ROC": "Europe",
    "SCG": "Europe",
    "TCH": "Europe",
    "URS": "Europe",
    "YUG": "Europe",
}


def add_continent(nocs: pd.DataFrame) -> pd.DataFrame:
    """Add 'continent' and 'iso3' (for maps) to nocs.csv using IOC codes.

    - continent: Continent_7, so North and South America are separate. Never NaN:
      teams without a territory (AIN, EOR) and unknown codes (BOC) are NEUTRAL.
    - iso3: missing when Plotly cannot draw the code on a map (AIN, EOR, historical
      codes, and KOS: Plotly 7.2 has no shape for Kosovo's "XKX").
    """
    df = nocs.copy()
    for col in ("code", "country", "continent"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    if df.empty:
        return df.assign(iso3=pd.Series(dtype="object"))

    logging.getLogger("country_converter").setLevel(logging.ERROR)
    table = coco.CountryConverter().data.dropna(subset=["IOC"]).set_index("IOC")
    df["continent"] = (
        df["code"].map(table["Continent_7"])
        .fillna(df["code"].map(CONTINENT_OVERRIDES))
        .fillna(NEUTRAL)
    )
    df["iso3"] = df["code"].map(table["ISO3"].drop("KOS"))
    return df
