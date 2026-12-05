"""The shipped model + demo sample + Streamlit app work together."""
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.fraud import data, predict

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_shipped_model_separates_fraud_in_sample():
    df = pd.read_csv(ROOT / "samples" / "sample_transactions.csv")
    p = predict.score(df)
    assert p[df[data.TARGET] == 1].mean() > 10 * p[df[data.TARGET] == 0].mean()
    flagged = p >= predict.load_bundle()["threshold"]
    assert (flagged & (df[data.TARGET] == 1)).sum() >= 8  # catches most of the 15 frauds


def test_app_renders_without_errors():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Flagged" in m.label for m in at.metric)


def test_app_threshold_slider_changes_flag_count():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    flagged = lambda: int(next(m.value for m in at.metric if m.label == "Flagged").replace(",", ""))
    low = flagged()
    at.sidebar.slider[0].set_value(0.99).run()
    assert flagged() <= low
