# Owner: M3 | Provides: dedupe_medals(medallists) -> pd.DataFrame
import pandas as pd


def dedupe_medals(medallists: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate medallists.csv to one row per medal (team medals counted once).

    Known data quirks to handle when implementing:
    - medallists.csv has one row per medallist person (multiple rows for team events).
    - Dedupe key: (discipline, event, medal_type, code_team if present else code_athlete).
    - Validate deduplicated country counts against medals_total.csv.
    """
    df = medallists.copy()
    for col in ("discipline", "event", "medal_type", "country_code"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    return df
