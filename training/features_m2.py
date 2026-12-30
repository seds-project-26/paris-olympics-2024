# Owner: M2 | Provides: load_profiles(), build_matrix() and build_features() for Model 2.
"""Athlete features for K-Means segmentation.

Events are capped at 3. Delegation size and interests are off by default;
interests are used by the brand score instead.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import DATASET_DIR

SEARCH_DIRS = (DATASET_DIR, DATASET_DIR / "processed", Path("prep/processed"))


def load_profiles() -> pd.DataFrame:
    for folder in SEARCH_DIRS:
        path = folder / "athlete_profiles.csv"
        if path.exists():
            print(f"Profiles: {path}")
            return pd.read_csv(path)
    raise FileNotFoundError("athlete_profiles.csv not found; run prep/prep_athletes.py")


def build_matrix(
    profiles: pd.DataFrame,
    sport_weight: float = 0.7,
    interest_weight: float = 0.0,
    use_delegation: bool = False,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Scaled numbers, weighted sport families and (optionally) weighted interests."""
    numeric = pd.DataFrame({
        "age": profiles["age"],
        "n_events": profiles["n_events"].clip(upper=3),
        "medal_points": np.log1p(profiles["medal_points"]),
        "reached_final": profiles["reached_final"],
    })
    if use_delegation:
        numeric["delegation_size"] = np.log1p(profiles["delegation_size"])
    scaler = StandardScaler().fit(numeric)
    parts = [
        pd.DataFrame(scaler.transform(numeric), columns=numeric.columns, index=profiles.index),
        pd.get_dummies(profiles["sport_family"], prefix="family", dtype=float) * sport_weight,
    ]
    if interest_weight > 0:
        flags = profiles.filter(like="interest_").astype(float)
        parts.append(flags * interest_weight)
    return pd.concat(parts, axis=1), scaler


def build_features(data: dict[str, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, None]:
    """Compatibility wrapper: clustering has no target."""
    return build_matrix(load_profiles())[0], None
