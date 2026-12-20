# Owner: M2 | Provides: build_features(data: dict) -> (X, y) for Model 3.
import pandas as pd


def build_features(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    """Build tabular feature matrix X and target y for Model 3."""
    raise NotImplementedError("M2: implement feature engineering for Model 3.")
