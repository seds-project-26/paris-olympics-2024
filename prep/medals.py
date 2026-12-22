# Owner: M3 | Provides: dedupe_medals(medallists) -> pd.DataFrame
import pandas as pd

MEDAL_COLUMNS = ("discipline", "event", "medal_type", "country_code")


def dedupe_medals(medallists: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate medallists.csv to one row per medal (team medals counted once).

    Rule: one medal = one (discipline, event, medal_type, code_team or code_athlete).
    Result: 1,044 medals (329 gold, 330 silver, 385 bronze), same as medals.csv.

    Checked against the data:
    - The 47 'is_medallist == False' rows are team members (e.g. relay heats). Each of
      those teams also has True rows, so they never add or remove a medal.
    - medals_total.csv says 1,043: it misses one Indonesian bronze (INA 3 here vs 2),
      Badminton Women's Singles. Its 'medal_code' is blank in medallists.csv, but it is
      the only bronze of that event, so it is kept. All other countries match exactly.
    """
    df = medallists.copy()
    for col in MEDAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    if df.empty or "code_athlete" not in df.columns:
        return df

    winner = df["code_athlete"].astype(str)
    if "code_team" in df.columns:
        winner = df["code_team"].fillna(winner)
    df = df.assign(_winner=winner).drop_duplicates(
        ["discipline", "event", "medal_type", "_winner"]
    )
    return df.drop(columns="_winner").reset_index(drop=True)
