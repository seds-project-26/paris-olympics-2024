# Owner: M4 | Provides: clean_schedule(schedules, venues) -> pd.DataFrame
import numpy as np
import pandas as pd

from config import ASSETS_DIR


def clean_schedule(
    schedules: pd.DataFrame, venues: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Clean schedules.csv and enrich with venue coordinates when available.

    Known data quirks to handle when implementing:
    - Exclude Opening Ceremony and Closing Ceremony rows.
    - schedules.venue names do NOT all match venues.csv; join using venue_code
      against Code_Site of the Paris 2024 competition sites CSV instead.
    - Load assets/venues_geo.csv when it exists to attach venue_name, lat, lon.
    """
    df = schedules.copy()
    geo_path = ASSETS_DIR / "venues_geo.csv"
    if geo_path.exists():
        _ = pd.read_csv(geo_path)

    for col in ("discipline", "venue_name"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    for col in ("lat", "lon"):
        if col not in df.columns:
            df[col] = np.nan
    return df
