"""Build the team-sport match winner dataset.

Usage: python -m prep.prep_matches --data artifacts/dataset --out artifacts/dataset
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import DATASET_DIR
from prep.common import continent_map, load, load_athletes, parse_list
from prep.continents import NEUTRAL

SPORTS = ["Basketball", "Handball", "Volleyball", "Football", "Water Polo"]
NUMERIC = ["height", "age", "delegation_size", "num_coaches"]
CONTINENTS = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]


def team_features(data_dir, win_rates: dict[str, float] | None = None) -> pd.DataFrame:
    athletes = load_athletes(data_dir).set_index("code")
    teams = load(data_dir, "teams")
    teams_sub = teams[teams["discipline"].isin(SPORTS)]
    cmap = continent_map(data_dir, extra_codes=teams_sub["country_code"])
    delegation = athletes.groupby("country_code").size()
    rates = win_rates or {}
    rows = []
    for t in teams_sub.itertuples():
        roster = athletes.reindex(parse_list(t.athletes_codes))
        continent = cmap.get(t.country_code, NEUTRAL)
        rows.append({
            "team_code": t.code, "sport": t.discipline, "gender": t.team_gender,
            "country_code": t.country_code, "continent": continent,
            "height": roster["height"].mean(), "age": roster["age"].mean(),
            "delegation_size": delegation.get(t.country_code, np.nan),
            "num_coaches": 0 if pd.isna(t.num_coaches) else t.num_coaches,
            "win_rate": float(rates.get(t.code, 0.5)),
        })
    return pd.DataFrame(rows)


def _schedule_start_dates(data_dir) -> dict[tuple[str, str, str], str]:
    """Map (discipline, gender, stage_slug) -> true match start_date from schedules.csv."""
    schedules = load(data_dir, "schedules")
    sub = schedules[schedules["discipline"].isin(SPORTS)].copy()
    sub["slug"] = sub["url"].fillna("").str.split("/").str[-1].str.lower()
    return dict(
        zip(zip(sub["discipline"], sub["gender"], sub["slug"]), sub["start_date"])
    )


def matches(data_dir) -> pd.DataFrame:
    """One row per decided match, with true start_date, gender, and both team codes."""
    start_dates = _schedule_start_dates(data_dir)
    rows, draws = [], 0
    for sport in SPORTS:
        results = load(data_dir, f"results/{sport}")
        results["slug"] = (
            results["stage_code"].str.extract(r"-+([A-Z0-9]+-[A-Z0-9-]+)$")[0].str.lower()
        )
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
            start_date = start_dates.get((sport, x["gender"], x["slug"]), x["date"])
            rows.append({
                "match_id": stage_code,
                "sport": sport,
                "gender": x["gender"],
                "stage": x["stage"],
                "date": start_date,
                "x": x["participant_code"],
                "y": y["participant_code"],
                "x_won": int(x_won),
            })
    print(f"Dropped {draws} draws")
    return pd.DataFrame(rows)


def _attach_win_rates(match_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute leak-free prior win rates (strictly earlier start_dt) and whole-Games win rates."""
    df = match_df.copy()
    df["_start_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["_start_dt", "match_id"]).reset_index(drop=True)

    wins: dict[str, int] = defaultdict(int)
    decided: dict[str, int] = defaultdict(int)
    prior_x = np.empty(len(df), dtype=float)
    prior_y = np.empty(len(df), dtype=float)

    # Group by exact start timestamp so simultaneous matches never see each other's outcomes.
    for _, idx in df.groupby("_start_dt", sort=True).groups.items():
        for i in idx:
            tx = df.at[i, "x"]
            ty = df.at[i, "y"]
            prior_x[i] = wins[tx] / decided[tx] if decided[tx] > 0 else 0.5
            prior_y[i] = wins[ty] / decided[ty] if decided[ty] > 0 else 0.5
        for i in idx:
            tx = df.at[i, "x"]
            ty = df.at[i, "y"]
            won = int(df.at[i, "x_won"])
            decided[tx] += 1
            decided[ty] += 1
            wins[tx] += won
            wins[ty] += 1 - won

    df["prior_x"] = prior_x
    df["prior_y"] = prior_y
    whole_rates = {
        team: (wins[team] / decided[team] if decided[team] > 0 else 0.5)
        for team in decided
    }
    return df.drop(columns=["_start_dt"]), whole_rates


def difference(a, b, prior_a: float | None = None, prior_b: float | None = None) -> dict[str, float]:
    """Features for 'team A minus team B'. Use this in the app too."""
    pa = a["win_rate"] if prior_a is None else prior_a
    pb = b["win_rate"] if prior_b is None else prior_b
    out: dict[str, float] = {"diff_prior_winrate": float(pa) - float(pb)}
    for c in NUMERIC:
        out[f"diff_{c}"] = float(a[c]) - float(b[c])
    for c in CONTINENTS:
        out[f"diff_{c}"] = float(int(a["continent"] == c) - int(b["continent"] == c))
    return out


def main(data_dir, out_dir, seed=42):
    raw_matches, whole_rates = _attach_win_rates(matches(data_dir))
    teams = team_features(data_dir, win_rates=whole_rates)
    lookup = teams.set_index("team_code").to_dict("index")
    rng = np.random.default_rng(seed)
    rows = []
    for m in raw_matches.to_dict("records"):
        a, b, a_won = m.pop("x"), m.pop("y"), m.pop("x_won")
        pa, pb = m.pop("prior_x"), m.pop("prior_y")
        if rng.random() < 0.5:  # random side, so "team A" carries no meaning
            a, b, a_won = b, a, 1 - a_won
            pa, pb = pb, pa
        rows.append({
            **m,
            "team_a": a,
            "team_b": b,
            **difference(lookup[a], lookup[b], prior_a=pa, prior_b=pb),
            "a_won": a_won,
        })
    df = pd.DataFrame(rows).sort_values(["date", "match_id"]).reset_index(drop=True)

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
    p.add_argument("--out", default=DATASET_DIR)
    args = p.parse_args()
    main(args.data, args.out)
