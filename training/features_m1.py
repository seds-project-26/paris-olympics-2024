# Owner: M2 | Provides: load_xy(), MatchFeatureTransformer, build_match_row() for Model 1.
"""Feature engineering and reusable scikit-learn pipeline transformer for Model 1.

Dataset v2 summary (artifacts/dataset/matches.csv):
- Rows: 307 decided matches across 5 team sports (5 draws excluded).
- Null rates: 0.0% across all diff_* and metadata columns in matches.csv and
  team_features.csv (any missing diff_* value at load/inference time is filled with 0.0).
- Class balance (a_won): 164 wins (53.4%) vs 143 losses (46.6%).
"""
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from config import DATASET_DIR
from prep.prep_matches import SPORTS, difference

META_COLUMNS = ["date", "sport", "gender", "team_a", "team_b"]
FEATURE_SETS = ("base", "prior", "sport_height", "both")


def feature_flags(name: str) -> tuple[bool, bool]:
    """Map feature set name -> (use_prior_winrate, use_sport_height)."""
    mapping = {
        "base": (False, False),
        "prior": (True, False),
        "sport_height": (False, True),
        "both": (True, True),
    }
    if name not in mapping:
        raise ValueError(f"Unknown feature set {name!r}; expected one of {FEATURE_SETS}")
    return mapping[name]


def feature_set_name(use_prior_winrate: bool, use_sport_height: bool) -> str:
    """Inverse of feature_flags()."""
    if use_prior_winrate and use_sport_height:
        return "both"
    if use_prior_winrate:
        return "prior"
    if use_sport_height:
        return "sport_height"
    return "base"


def load_xy(
    dataset_dir: Path = DATASET_DIR,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load matches.csv and return (X, y, meta).

    - X: all diff_* columns, with any missing values filled with 0.0.
    - y: binary target a_won (int).
    - meta: date, sport, gender, team_a, team_b.
    """
    path = Path(dataset_dir) / "matches.csv"
    df = pd.read_csv(path)
    diff_cols = [c for c in df.columns if c.startswith("diff_")]
    X = df[diff_cols].fillna(0.0).astype(float)
    y = df["a_won"].astype(int)
    meta = df[META_COLUMNS].copy()
    return X, y, meta


def make_model_input(X: pd.DataFrame, sport: pd.Series | str) -> pd.DataFrame:
    """Combine diff_* features with sport column expected by MatchFeatureTransformer."""
    out = X.copy()
    out["sport"] = sport.values if isinstance(sport, pd.Series) else sport
    return out


def build_match_row(
    team_a_row: Mapping | pd.Series,
    team_b_row: Mapping | pd.Series,
    sport: str,
) -> pd.DataFrame:
    """Build a single-row model input DataFrame from two team_features rows (app inference)."""
    diffs = difference(team_a_row, team_b_row)
    row = pd.DataFrame([diffs]).fillna(0.0)
    return make_model_input(row, sport)


class MatchFeatureTransformer(BaseEstimator, TransformerMixin):
    """Scale diff_* with StandardScaler(with_mean=False), then add diff_height x sport."""

    def __init__(
        self,
        use_prior_winrate: bool = True,
        use_sport_height: bool = True,
        sports: tuple[str, ...] = tuple(SPORTS),
    ) -> None:
        self.use_prior_winrate = use_prior_winrate
        self.use_sport_height = use_sport_height
        self.sports = sports

    def fit(self, X: pd.DataFrame, y=None):
        diff_cols = [c for c in X.columns if c.startswith("diff_")]
        if not self.use_prior_winrate:
            diff_cols = [c for c in diff_cols if c != "diff_prior_winrate"]
        self.diff_cols_ = diff_cols
        self.height_idx_ = self.diff_cols_.index("diff_height")

        self.scaler_ = StandardScaler(with_mean=False)
        self.scaler_.fit(X[self.diff_cols_].fillna(0.0).to_numpy(dtype=float))

        names = list(self.diff_cols_)
        if self.use_sport_height:
            names.extend(f"diff_height_x_{s}" for s in self.sports)
        self.feature_names_out_ = names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        scaled = self.scaler_.transform(
            X[self.diff_cols_].fillna(0.0).to_numpy(dtype=float)
        )
        if not self.use_sport_height:
            return scaled

        sport_vals = X["sport"].to_numpy()
        scaled_height = scaled[:, self.height_idx_]
        interactions = np.column_stack(
            [scaled_height * (sport_vals == s).astype(float) for s in self.sports]
        )
        return np.hstack([scaled, interactions])

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)


def build_features(
    data: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compatibility wrapper around load_xy() returning (X, y)."""
    X, y, _ = load_xy()
    return X, y
