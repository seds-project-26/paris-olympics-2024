# Owner: M4 | Provides: clean_athletes(raw_athletes) -> pd.DataFrame
import numpy as np
import pandas as pd


def clean_athletes(raw_athletes: pd.DataFrame) -> pd.DataFrame:
    """Clean raw athletes.csv into the canonical 'athletes' table.

    Known data quirks to handle when implementing:
    - 'disciplines' is stored as a string like "['Swimming']" and two rows are
      malformed without quotes ([Athletics], [Equestrian]); parse into list[str]
      column 'disc_list'.
    - 'height' and 'weight' encode missing values as 0; convert 0 to NaN in
      'height_cm' and 'weight_kg'.
    - Compute 'age' at 2024-07-26 from 'birth_date'.
    - Preserve raw text columns alongside cleaned columns.
    """
    df = raw_athletes.copy()
    for col in ("code", "name", "gender", "country_code", "coach"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    if "height_cm" not in df.columns:
        df["height_cm"] = np.nan
    if "weight_kg" not in df.columns:
        df["weight_kg"] = np.nan
    if "age" not in df.columns:
        df["age"] = np.nan
    if "disc_list" not in df.columns:
        df["disc_list"] = [[] for _ in range(len(df))]
    return df
