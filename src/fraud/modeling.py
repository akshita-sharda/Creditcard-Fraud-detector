"""Models, threshold choice and evaluation."""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

SEED = 42


def _scaler() -> ColumnTransformer:
    # V1..V28 are already PCA outputs. Only hour and amount need scaling.
    return ColumnTransformer(
        [("scale", StandardScaler(), ["hour", "log_amount"])], remainder="passthrough"
    )


def build_models(seed: int = SEED) -> dict:
    return {
        "Baseline (always 'legit')": DummyClassifier(strategy="most_frequent"),
        "Logistic regression (class weights)": ImbPipeline([
            ("prep", _scaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
        ]),
        "Logistic regression + SMOTE": ImbPipeline([
            ("prep", _scaler()),
            ("smote", SMOTE(random_state=seed)),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        # Only ~300 fraud rows in training, so unregularised trees memorise them
        # (validation AP ~0.2-0.5). L2 + larger leaves fixed that (AP ~0.82);
        # these values were chosen on the validation split, never on test.
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=5, l2_regularization=1.0,
            min_samples_leaf=40, early_stopping=False, random_state=seed,
        ),
    }


def scores(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def pick_threshold(y_true, y_score, target_recall: float = 0.80) -> float:
    """Highest-precision threshold that still catches `target_recall` of fraud.

    Chosen on validation data only. The recall target is a business decision
    (cost of a missed fraud vs cost of a blocked good customer), not a
    modelling one, so it's an explicit argument.
    """
    if np.ptp(y_score) == 0:  # constant scores (the baseline): nothing to tune
        return 0.5
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    prec, rec = prec[:-1], rec[:-1]  # align with thr
    ok = rec >= target_recall
    if not ok.any():
        return float(thr[np.argmax(rec)])
    idx = np.where(ok)[0]
    return float(thr[idx[np.argmax(prec[idx])]])


def evaluate(y_true, y_score, threshold: float) -> dict:
    pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    has_both = len(set(np.asarray(y_true))) == 2
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_score)) if has_both else None,
        "roc_auc": float(roc_auc_score(y_true, y_score)) if has_both else None,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def bootstrap_ci(y_true, y_score, threshold: float, n: int = 1000, seed: int = SEED) -> dict:
    """95% bootstrap intervals for precision / recall / PR-AUC.

    The test set holds only ~100 frauds, so a single precision or recall
    figure is much less certain than three decimals suggest.
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].sum() == 0:
            continue
        pred = (y_score[i] >= threshold).astype(int)
        rows.append((precision_score(y_true[i], pred, zero_division=0),
                     recall_score(y_true[i], pred, zero_division=0),
                     average_precision_score(y_true[i], y_score[i])))
    lo, hi = np.percentile(rows, [2.5, 97.5], axis=0)
    return {k: [float(a), float(b)] for k, a, b in zip(("precision", "recall", "pr_auc"), lo, hi)}
