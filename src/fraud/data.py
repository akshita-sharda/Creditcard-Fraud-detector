"""Loading, validating and splitting the transaction data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time", *V_COLS, "Amount"]
TARGET = "Class"
FEATURES = ["hour", "log_amount", *V_COLS]

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "creditcard.csv"


class DataError(ValueError):
    """Raised when the input does not look like the expected dataset."""


def validate(df: pd.DataFrame, need_target: bool = True) -> pd.DataFrame:
    """Fail loudly on bad input instead of training on garbage."""
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if df[RAW_COLS].isna().any().any():
        raise DataError("feature columns contain missing values")
    if (df["Amount"] < 0).any():
        raise DataError("negative transaction amounts found")
    if need_target:
        if TARGET not in df.columns:
            raise DataError(f"missing target column '{TARGET}'")
        if not set(df[TARGET].unique()) <= {0, 1}:
            raise DataError("target must be 0/1")
        if df[TARGET].sum() < 10:
            raise DataError("too few fraud examples to train or evaluate on")
    return df


def load(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"{path} not found. Run: python scripts/download_data.py")
    return validate(pd.read_csv(path))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs. `Time` is seconds since the first transaction (about two
    days of data), so raw Time can't generalise. Hour-of-day can."""
    out = pd.DataFrame(index=df.index)
    out["hour"] = (df["Time"] % 86400) / 3600.0
    out["log_amount"] = np.log1p(df["Amount"])
    for c in V_COLS:
        out[c] = df[c]
    return out[FEATURES]


def split(df: pd.DataFrame, seed: int = 42):
    """Stratified 60 / 20 / 20 train / validation / test.

    Validation picks the model and the decision threshold. Test is touched
    once, at the end, so its numbers aren't tuned on.
    """
    X, y = add_features(df), df[TARGET].astype(int)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed
    )
    return X_tr, X_val, X_te, y_tr, y_val, y_te
