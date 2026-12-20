# Owner: M3 | Provides: add_continent(nocs) -> pd.DataFrame
import pandas as pd


def add_continent(nocs: pd.DataFrame) -> pd.DataFrame:
    """Add 'continent' column to nocs.csv using IOC codes.

    Known data quirks to handle when implementing:
    - Map IOC codes via country_converter (src='IOC', to='Continent_7').
    - Codes country_converter cannot map (e.g., AIN, EOR, and historical codes)
      require a manual override dictionary.
    """
    df = nocs.copy()
    for col in ("code", "country", "continent"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    return df
