"""Build the team-sport match winner dataset.

Usage: python prep_matches.py --data data --out processed
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import CONTINENT, load, load_athletes, parse_list
from config import DATASET_DIR

SPORTS = ["Basketball", "Handball", "Volleyball", "Football", "Water Polo"]
NUMERIC = ["height", "age", "delegation_size", "num_coaches"]
CONTINENTS = ["Africa", "Americas", "Asia", "Europe", "Oceania"]


def team_features(data_dir):
    athletes = load_athletes(data_dir).set_index("code")
    teams = load(data_dir, "teams")
    delegation = athletes.groupby("country_code").size()
    rows = []
    for t in teams[teams["discipline"].isin(SPORTS)].itertuples():
        roster = athletes.reindex(parse_list(t.athletes_codes))
        continent = CONTINENT.get(t.country_code, "Other")
        rows.append({
            "team_code": t.code, "sport": t.discipline, "gender": t.team_gender,
            "country_code": t.country_code, "continent": continent,
            "height": roster["height"].mean(), "age": roster["age"].mean(),
            "delegation_size": delegation.get(t.country_code, np.nan),
            "num_coaches": 0 if pd.isna(t.num_coaches) else t.num_coaches,
        })
    return pd.DataFrame(rows)


def matches(data_dir):
    """One row per decided match, with both team codes."""
    rows, draws = [], 0
    for sport in SPORTS:
        results = load(data_dir, f"results/{sport}")
        for stage_code, g in results.groupby("stage_code"):
            assert len(g) == 2, f"{stage_code}: expected 2 rows, got {len(g)}"
            x, y = g.sort_values("participant_code").to_dict("records")
            # result_WLT first (covers penalty shootouts), score as fallback
            if x["result_WLT"] == "W" or y["result_WLT"] == "L":
                x_won = True
            elif x["result_WLT"] == "L" or y["result_WLT"] == "W":
                x_won = False
            elif float(x["result"]) != float(y["result"]):
                x_won = float(x["result"]) > float(y["result"])
            else:
                draws += 1
                continue
            rows.append({"match_id": stage_code, "sport": sport, "stage": x["stage"],
                         "date": x["date"], "x": x["participant_code"],
                         "y": y["participant_code"], "x_won": int(x_won)})
    print(f"Dropped {draws} draws")
    return pd.DataFrame(rows)


def difference(a, b):
    """Features for "team A minus team B". Use this in the app too."""
    out = {f"diff_{c}": a[c] - b[c] for c in NUMERIC}
    for c in CONTINENTS:
        out[f"diff_{c}"] = int(a["continent"] == c) - int(b["continent"] == c)
    return out


def main(data_dir, out_dir, seed=42):
    teams = team_features(data_dir)
    lookup = teams.set_index("team_code").to_dict("index")
    rng = np.random.default_rng(seed)
    rows = []
    for m in matches(data_dir).to_dict("records"):
        a, b, a_won = m.pop("x"), m.pop("y"), m.pop("x_won")
        if rng.random() < 0.5:  # random side, so "team A" carries no meaning
            a, b, a_won = b, a, 1 - a_won
        rows.append({**m, "team_a": a, "team_b": b,
                     **difference(lookup[a], lookup[b]), "a_won": a_won})
    df = pd.DataFrame(rows).sort_values(["date", "match_id"])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "matches.csv", index=False)
    teams.to_csv(out / "team_features.csv", index=False)
    print(df.shape, "share of A wins:", round(df.a_won.mean(), 3))
    print(df.groupby("sport").size().to_string())
    print("Missing values:", int(df.isna().sum().sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATASET_DIR)
    p.add_argument("--out", default=f"{DATASET_DIR}/processed")
    args = p.parse_args()
    main(args.data, args.out)
