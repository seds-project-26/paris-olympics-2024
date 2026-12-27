# Owner: M4 | Provides: clean_athletes(raw_athletes) -> pd.DataFrame
import pandas as pd

GAMES_START = pd.Timestamp("2024-07-26")


def _parse_list(value) -> list[str]:
    """Handles "['Swimming']" and the unquoted "[Athletics]"."""
    if not isinstance(value, str):
        return []
    parts = (p.strip().strip("'\"") for p in value.strip("[]").split(","))
    return [p for p in parts if p]


def clean_athletes(raw_athletes: pd.DataFrame) -> pd.DataFrame:
    """Add disc_list, height_cm, weight_kg and age; keep the raw columns."""
    df = raw_athletes.copy()
    for col in ("code", "name", "gender", "country_code", "coach",
                "disciplines", "height", "weight", "birth_date"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    df["disc_list"] = df["disciplines"].apply(_parse_list)
    for raw, clean in (("height", "height_cm"), ("weight", "weight_kg")):
        values = pd.to_numeric(df[raw], errors="coerce")
        df[clean] = values.where(values > 0)  # 0 means missing
    born = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = (GAMES_START - born).dt.days // 365.25
    return df
