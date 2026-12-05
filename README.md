# 💳 Credit Card Fraud Detector

A fraud-detection pipeline on the public European card-transactions dataset (284,807 transactions, only **492 fraud**), built around the part that actually matters: **catching fraud without drowning people in false alarms**.

<p align="center"><img src="docs/screenshots/app.png" width="85%" alt="Streamlit app scoring held-out transactions"></p>

## Results (held-out test set)

Split is stratified 60 / 20 / 20. **Validation** picks the model and the alert threshold; **test** is only used for the numbers below. The threshold is set to catch about 80% of fraud on validation data, because that recall target is a business decision, not a modelling one.

| Model | PR-AUC | Precision | Recall | Frauds caught | Missed | False alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (always 'legit') | 0.002 | 0.00 | 0.00 | 0 | 99 | 0 |
| Logistic regression (class weights) | 0.760 | 0.74 | 0.83 | 82 | 17 | 29 |
| Logistic regression + SMOTE | 0.768 | 0.75 | 0.83 | 82 | 17 | 27 |
| Gradient boosting ✅ | 0.854 | 0.85 | 0.83 | 82 | 17 | 15 |

The test set has only **99 frauds**, so these figures are uncertain. 95% bootstrap intervals for the selected model: precision **0.77 to 0.91**, recall **0.76 to 0.90**, PR-AUC **0.79 to 0.92**. I haven't run a significance test between models, so don't read the ranking as settled: with ~99 frauds, differences of a few points could be noise.

<p align="center">
  <img src="artifacts/pr_curve.png" width="48%" alt="Precision-recall curves">
  <img src="artifacts/confusion_matrix.png" width="40%" alt="Confusion matrix">
</p>

### Why PR-AUC, not accuracy
Only 0.17% of transactions are fraud, so a model that says "legit" every time is 99.8% accurate and catches nothing (first row). Precision-recall metrics are what show whether a model is useful here.

### What I learned along the way
- **My first gradient-boosting run scored PR-AUC 0.56 and was worse than logistic regression.** With only ~300 training frauds, unregularised trees memorise them. Adding L2 regularisation and larger leaves (chosen on validation data, not test) lifted validation PR-AUC from about 0.46 to 0.82. Defaults are not always a fair comparison.
- **SMOTE barely helped** (0.768 vs 0.760 for plain class weights). It's included so the comparison is on record.
- Raw `Time` is seconds since the first transaction (about two days), which can't generalise, so the model uses **hour of day** instead.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py     # ~150 MB, kept out of git
python train.py                     # trains, evaluates, writes artifacts/
streamlit run app.py                # demo app
python -m pytest -q                 # 16 tests, no dataset needed
```

The repo ships a trained model (`artifacts/model.joblib`) and a 100-row held-out demo sample, so the app runs right after install, without downloading anything.

## Project layout

```
src/fraud/data.py       load, validate, features, stratified split
src/fraud/modeling.py   models, threshold selection, metrics, bootstrap CIs
src/fraud/predict.py    load the saved model and score transactions
train.py                end-to-end training and evaluation
app.py                  Streamlit demo (sample data or your own CSV)
tests/                  validation, split, threshold, metric and app tests
```

## Limitations (please read)
- Two days of **2013 European** transactions with **anonymised PCA features**. It says nothing about fraud patterns today or elsewhere, and the features can't be interpreted.
- Fraud drifts. A real deployment needs monitoring, retraining and a human or rules layer for the final decision.
- The threshold trades missed fraud against false alarms. Change it in the app and see both move.
- Fraud-detection outputs are decision-support signals, not final financial decisions.

## Data and credit
Dataset: Worldline and the Machine Learning Group of ULB, released under the Open Database License (ODbL). `samples/sample_transactions.csv` is a 100-row excerpt for the demo.

---
Built by [Akshita Sharda](https://github.com/akshita-sharda).
