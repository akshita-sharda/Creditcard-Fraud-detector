"""Load the trained model and score transactions."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from . import data

ART = Path(__file__).resolve().parents[2] / "artifacts"


@lru_cache(maxsize=1)
def load_bundle(path: str | Path = ART / "model.joblib") -> dict:
    return joblib.load(path)


def score(df: pd.DataFrame, bundle: dict | None = None) -> pd.Series:
    """Fraud probability for each row of a raw-format transactions frame."""
    bundle = bundle or load_bundle()
    data.validate(df, need_target=False)
    X = data.add_features(df)
    return pd.Series(bundle["model"].predict_proba(X)[:, 1], index=df.index, name="fraud_probability")
