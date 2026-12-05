"""Fast tests on small synthetic data, so CI never needs the 150 MB dataset."""
import numpy as np
import pandas as pd
import pytest

from src.fraud import data, modeling


def make_df(n=2000, frauds=60, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=data.V_COLS)
    df["Time"] = np.sort(rng.integers(0, 172_800, n))
    df["Amount"] = rng.gamma(2.0, 30.0, n)
    df[data.TARGET] = 0
    idx = rng.choice(n, frauds, replace=False)
    df.loc[idx, data.TARGET] = 1
    df.loc[idx, "V1"] += 3.0  # make the fraud learnable
    return df


def test_validate_accepts_good_data():
    assert len(data.validate(make_df())) == 2000


@pytest.mark.parametrize("breaker", ["drop_col", "nan", "negative", "bad_target", "few_fraud"])
def test_validate_rejects_bad_data(breaker):
    df = make_df()
    if breaker == "drop_col":
        df = df.drop(columns=["V3"])
    elif breaker == "nan":
        df.loc[0, "V1"] = np.nan
    elif breaker == "negative":
        df.loc[0, "Amount"] = -5
    elif breaker == "bad_target":
        df.loc[0, data.TARGET] = 2
    else:
        df[data.TARGET] = 0
    with pytest.raises(data.DataError):
        data.validate(df)


def test_split_is_stratified_and_disjoint():
    df = make_df()
    X_tr, X_val, X_te, y_tr, y_val, y_te = data.split(df)
    assert len(X_tr) + len(X_val) + len(X_te) == len(df)
    assert not (set(X_tr.index) & set(X_te.index)) and not (set(X_val.index) & set(X_te.index))
    rates = [y.mean() for y in (y_tr, y_val, y_te)]
    assert max(rates) - min(rates) < 0.01


def test_features_exclude_raw_time_and_target():
    X = data.add_features(make_df())
    assert "Time" not in X and data.TARGET not in X
    assert X["hour"].between(0, 24).all()


def test_pick_threshold_meets_recall_target():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(900), np.ones(100)].astype(int)
    s = np.r_[rng.beta(1, 8, 900), rng.beta(6, 2, 100)]
    thr = modeling.pick_threshold(y, s, target_recall=0.8)
    assert modeling.evaluate(y, s, thr)["recall"] >= 0.8


def test_pick_threshold_handles_constant_scores():
    assert modeling.pick_threshold(np.array([0, 0, 1]), np.zeros(3)) == 0.5


def test_evaluate_counts_add_up():
    y = np.array([0, 0, 1, 1, 1]); s = np.array([0.1, 0.9, 0.8, 0.2, 0.7])
    m = modeling.evaluate(y, s, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)


def test_models_beat_the_do_nothing_baseline():
    df = make_df()
    X_tr, X_val, X_te, y_tr, y_val, y_te = data.split(df)
    models = modeling.build_models()
    for name in ("Logistic regression (class weights)", "Gradient boosting"):
        m = models[name].fit(X_tr, y_tr)
        assert modeling.evaluate(y_te, modeling.scores(m, X_te), 0.5)["pr_auc"] > 0.5
    base = models["Baseline (always 'legit')"].fit(X_tr, y_tr)
    thr = modeling.pick_threshold(y_val, modeling.scores(base, X_val))
    assert modeling.evaluate(y_te, modeling.scores(base, X_te), thr)["recall"] == 0


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(900), np.ones(100)].astype(int)
    s = np.r_[rng.beta(1, 8, 900), rng.beta(6, 2, 100)]
    ci = modeling.bootstrap_ci(y, s, 0.5, n=200)
    point = modeling.evaluate(y, s, 0.5)
    assert ci["recall"][0] <= point["recall"] <= ci["recall"][1]
