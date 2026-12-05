"""Streamlit demo: score transactions with the trained fraud model.

    streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.fraud import data, predict

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")


@st.cache_resource
def bundle():
    return predict.load_bundle()


@st.cache_data
def sample():
    return pd.read_csv(ROOT / "samples" / "sample_transactions.csv")


b = bundle()
metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
best = metrics["models"][metrics["selected"]]["test"]
ci = metrics["models"][metrics["selected"]].get("test_95ci", {})

st.title("💳 Credit Card Fraud Detector")
st.caption("A decision-support demo. It ranks transactions by fraud risk. It does not approve or block anything.")

with st.sidebar:
    st.header("Alert threshold")
    thr = st.slider("Flag when fraud probability is at least", 0.01, 0.99,
                    float(round(b["threshold"], 3)), 0.001, format="%.3f",
                    help="Lower = catch more fraud but more false alarms. "
                         f"Default {b['threshold']:.3f} was tuned on validation data to catch about "
                         f"{metrics['target_recall']:.0%} of fraud.")
    st.markdown(f"**Model:** {b['name']}")

tab_try, tab_eval = st.tabs(["Try it", "How good is it?"])

with tab_try:
    src = st.radio("Transactions", ["Demo sample (100 held-out rows)", "Upload a CSV"], horizontal=True)
    df = None
    if src.startswith("Demo"):
        df = sample()
        st.caption("15 real frauds and 85 legitimate rows the model never saw during training or tuning.")
    else:
        up = st.file_uploader("CSV with columns Time, V1..V28, Amount (optional Class)", type="csv")
        if up is not None:
            try:
                df = data.validate(pd.read_csv(up), need_target=False)
            except data.DataError as e:
                st.error(f"Can't use that file: {e}")
            except Exception:
                st.error("That doesn't look like a readable CSV.")
    if df is not None:
        if len(df) > 50_000:
            st.warning("Large file, scoring the first 50,000 rows only.")
            df = df.head(50_000)
        out = df.copy()
        out.insert(0, "fraud_probability", predict.score(df, b).round(4))
        out["flagged"] = out["fraud_probability"] >= thr
        c1, c2, c3 = st.columns(3)
        c1.metric("Transactions", f"{len(out):,}")
        c2.metric("Flagged", f"{int(out['flagged'].sum()):,}")
        if "Class" in out:
            real = int(out["Class"].sum())
            caught = int((out["flagged"] & (out["Class"] == 1)).sum())
            c3.metric("Real frauds caught", f"{caught} / {real}")
        cols = ["fraud_probability", "flagged", "Amount"] + (["Class"] if "Class" in out else [])
        st.dataframe(out.sort_values("fraud_probability", ascending=False)[cols],
                     width='stretch', hide_index=True, height=360)

with tab_eval:
    st.subheader("Held-out test results")
    st.write(f"Test set: {metrics['split']['test']:,} transactions, of which "
             f"**{best['tp'] + best['fn']} are fraud**. At the default threshold the model caught "
             f"**{best['tp']}**, missed **{best['fn']}**, and raised **{best['fp']} false alarms**.")
    if ci:
        st.write(f"95% intervals (bootstrap): precision {ci['precision'][0]:.2f}-{ci['precision'][1]:.2f}, "
                 f"recall {ci['recall'][0]:.2f}-{ci['recall'][1]:.2f}. "
                 "With so few frauds in the test set, these are wide.")
    a, c = st.columns(2)
    a.image(str(ROOT / "artifacts" / "pr_curve.png"))
    c.image(str(ROOT / "artifacts" / "confusion_matrix.png"))
    st.info("Limits: the data is two days of European card transactions from 2013, with anonymised "
            "PCA features. Real fraud patterns drift, so a deployed model would need monitoring and "
            "retraining, and a human or rules layer for the final call.")
