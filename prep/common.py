"""Shared loading and cleaning for both models."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

GAMES_START = pd.Timestamp("2024-07-26")

# Olympic (NOC) codes, not ISO codes
_CONTINENTS = {
    "Africa": "ALG ANG BDI BEN BOT BUR CAF CGO CHA CIV CMR COD COM CPV DJI EGY ERI ETH GAB GAM GBS "
              "GEQ GHA GUI KEN LBA LBR LES MAD MAR MAW MLI MOZ MRI MTN NAM NGR NIG RSA RWA SEN SEY "
              "SLE SOM SSD STP SUD SWZ TAN TOG TUN UGA ZAM ZIM",
    "Americas": "ANT ARG ARU BAH BAR BER BIZ BOL BRA CAN CAY CHI COL CRC CUB DMA DOM ECU ESA GRN GUA "
                "GUY HAI HON ISV IVB JAM LCA MEX NCA PAN PAR PER PUR SKN SUR TTO URU USA VEN VIN",
    "Asia": "AFG BAN BHU BRN BRU CAM CHN HKG INA IND IRI IRQ JOR JPN KAZ KGZ KOR KSA KUW LAO LBN MAS "
            "MDV MGL MYA NEP OMA PAK PHI PLE PRK QAT SGP SRI SYR THA TJK TKM TLS TPE UAE UZB VIE YEM",
    "Europe": "ALB AND ARM AUT AZE BEL BIH BUL CRO CYP CZE DEN ESP EST FIN FRA GBR GEO GER GRE HUN IRL "
              "ISL ISR ITA KOS LAT LIE LTU LUX MDA MKD MLT MNE MON NED NOR POL POR ROU SLO SMR SRB "
              "SUI SVK SWE TUR UKR",
    "Oceania": "ASA AUS COK FIJ FSM GUM KIR MHL NRU NZL PLW PNG SAM SOL TGA TUV VAN",
}
CONTINENT = {code: name for name, codes in _CONTINENTS.items() for code in codes.split()}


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


def load_athletes(data_dir):
    a = load(data_dir, "athletes")
    a = a[a["function"] == "Athlete"].drop_duplicates("code").copy()
    # 0 means "unknown" in this dataset
    a["height"] = a["height"].where(a["height"] > 0)
    a["age"] = (GAMES_START - pd.to_datetime(a["birth_date"], errors="coerce")).dt.days / 365.25
    a["continent"] = a["country_code"].map(CONTINENT).fillna("Other")
    a["delegation_size"] = a.groupby("country_code")["code"].transform("size")
    return a
