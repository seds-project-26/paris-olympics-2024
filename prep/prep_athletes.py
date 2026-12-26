"""Build athlete profiles, the K-Means matrix and the encoded brand table.

Usage: python prep_athletes.py --data data --out processed --brands brands.csv
"""
import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common import load, load_athletes, parse_list
from config import DATASET_DIR


FAMILIES = {
    "aquatics": ["Swimming", "Marathon Swimming", "Diving", "Artistic Swimming", "Water Polo"],
    "ball": ["Football", "Basketball", "3x3 Basketball", "Handball", "Volleyball",
             "Beach Volleyball", "Hockey", "Rugby Sevens"],
    "combat": ["Boxing", "Judo", "Taekwondo", "Wrestling", "Fencing"],
    "racket": ["Tennis", "Table Tennis", "Badminton"],
    "urban": ["Skateboarding", "Breaking", "Surfing", "Sport Climbing", "Cycling BMX Freestyle",
              "Cycling BMX Racing"],
    "endurance": ["Athletics", "Triathlon", "Cycling Road", "Cycling Track",
                  "Cycling Mountain Bike", "Rowing", "Canoe Sprint", "Canoe Slalom",
                  "Modern Pentathlon"],
    "strength_skill": ["Weightlifting", "Artistic Gymnastics", "Rhythmic Gymnastics",
                       "Trampoline Gymnastics"],
    "precision": ["Archery", "Shooting", "Golf", "Equestrian", "Sailing"],
}
FAMILY_OF = {sport: fam for fam, sports in FAMILIES.items() for sport in sports}

INTERESTS = {
    "music": r"music|sing(?:ing)?\b|guitar|piano|danc",
    "gaming": r"video ?game|gaming|playstation|e-?sport",
    "fashion": r"fashion|cloth|sneaker|beauty|make-?up|modell?ing",
    "travel": r"travel",
    "food": r"cook|bak(?:e|ing)|food|coffee",
    "reading": r"read|book",
    "outdoors": r"surf|hik|fish|camping|nature|ski(?:ing)?\b",
    "screen": r"movie|film|cinema|television|series|netflix",
}
FINAL = re.compile(r"^(gold medal|bronze medal|final$|final a$)", re.I)


def medal_counts(data_dir):
    m = load(data_dir, "medallists")
    code = "code_athlete" if "code_athlete" in m else "code"
    m[code] = m[code].astype(str)
    counts = pd.crosstab(m[code], m["medal_type"])
    counts = counts.reindex(columns=["Gold Medal", "Silver Medal", "Bronze Medal"], fill_value=0)
    counts.columns = ["gold", "silver", "bronze"]
    return counts


def finalists(data_dir):
    """Codes of athletes who appeared in a final, directly or through a team."""
    teams = load(data_dir, "teams")
    members = dict(zip(teams["code"], teams["athletes_codes"].map(parse_list)))
    found = set()
    for path in (Path(data_dir) / "results").glob("*.csv"):
        r = pd.read_csv(path, usecols=["stage", "participant_code"], dtype=str).dropna()
        for code in r.loc[r["stage"].str.match(FINAL), "participant_code"]:
            found.update(members.get(code, [code]))
    return found


def build_profiles(data_dir):
    a = load_athletes(data_dir)
    n_before = len(a)
    a = a[a["age"] >= 18].copy()  # no sponsorship matching for minors
    print(f"Removed {n_before - len(a)} athletes under 18 or with no birth date")

    a["sport"] = a["disciplines"].map(lambda s: (parse_list(s) or ["Unknown"])[0])
    a["sport_family"] = a["sport"].map(FAMILY_OF).fillna("other")
    a["n_events"] = a["events"].map(lambda s: len(parse_list(s)))

    a = a.merge(medal_counts(data_dir), left_on="code", right_index=True, how="left")
    a[["gold", "silver", "bronze"]] = a[["gold", "silver", "bronze"]].fillna(0).astype(int)
    a["medal_points"] = 3 * a["gold"] + 2 * a["silver"] + a["bronze"]
    a["reached_final"] = a["code"].isin(finalists(data_dir)).astype(int)

    hobbies = a["hobbies"].fillna("").str.lower()
    for name, pattern in INTERESTS.items():
        a[f"interest_{name}"] = hobbies.str.contains(r"\b(?:" + pattern + ")", regex=True).astype(int)
    a["has_hobbies"] = a["hobbies"].notna().astype(int)

    keep = ["code", "name", "gender", "country_code", "continent", "sport", "sport_family",
            "age", "height", "n_events", "gold", "silver", "bronze", "medal_points",
            "reached_final", "delegation_size", "has_hobbies"]
    return a[keep + [f"interest_{n}" for n in INTERESTS]].reset_index(drop=True)


def kmeans_matrix(profiles):
    """Height (mostly missing), gender and country are left out on purpose."""
    numeric = pd.DataFrame({
        "age": profiles["age"],
        "n_events": profiles["n_events"],
        "medal_points": np.log1p(profiles["medal_points"]),
        "reached_final": profiles["reached_final"],
        "delegation_size": np.log1p(profiles["delegation_size"]),
    })
    scaler = StandardScaler().fit(numeric)
    scaled = pd.DataFrame(scaler.transform(numeric), columns=numeric.columns)
    # Down-weighted so sport does not dominate the distance
    family = pd.get_dummies(profiles["sport_family"], prefix="family", dtype=float) * 0.7
    X = pd.concat([scaled, family], axis=1)
    X.insert(0, "code", profiles["code"])
    return X, scaler


def encode_brands(path):
    b = pd.read_csv(path)
    for fam in FAMILIES:
        b[f"family_{fam}"] = b["sport_families"].str.split(";").map(lambda s: int(fam in s))
    for name in INTERESTS:
        b[f"interest_{name}"] = b["interests"].str.split(";").map(lambda s: int(name in s))
    unknown = {x for s in b["sport_families"].str.split(";") for x in s} - set(FAMILIES)
    unknown |= {x for s in b["interests"].str.split(";") for x in s} - set(INTERESTS)
    assert not unknown, f"Unknown values in brands.csv: {unknown}"
    return b


def main(data_dir, out_dir, brands_path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    profiles = build_profiles(data_dir)
    X, scaler = kmeans_matrix(profiles)
    assert not X.isna().any().any() and len(X) == len(profiles)

    profiles.to_csv(out / "athlete_profiles.csv", index=False)
    X.to_csv(out / "athlete_kmeans_matrix.csv", index=False)
    encode_brands(brands_path).to_csv(out / "brands_encoded.csv", index=False)
    joblib.dump(scaler, out / "athlete_scaler.joblib")

    print("profiles", profiles.shape, "matrix", X.shape)
    cols = ["reached_final", "has_hobbies"] + [f"interest_{n}" for n in INTERESTS]
    print(profiles[cols].mean().round(3).to_string())
    print("medallists:", int((profiles.medal_points > 0).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATASET_DIR)
    p.add_argument("--out", default=f"{DATASET_DIR}/processed")
    p.add_argument("--brands", default=f"{DATASET_DIR}/brands.csv")
    args = p.parse_args()
    main(args.data, args.out, args.brands)
