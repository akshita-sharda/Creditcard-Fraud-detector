"""Train every model, pick one on validation data, report once on test.

    python scripts/download_data.py
    python train.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from src.fraud import data, modeling

ART = Path(__file__).resolve().parent / "artifacts"
PINK, DARK = "#D6336C", "#5C3A4A"


def main(path, target_recall: float) -> None:
    df = data.load(path)
    X_tr, X_val, X_te, y_tr, y_val, y_te = data.split(df)
    print(f"rows {len(df):,}  frauds {int(df[data.TARGET].sum())} "
          f"({df[data.TARGET].mean():.3%})  train/val/test {len(X_tr):,}/{len(X_val):,}/{len(X_te):,}")

    results, fitted = {}, {}
    for name, model in modeling.build_models().items():
        model.fit(X_tr, y_tr)
        s_val, s_te = modeling.scores(model, X_val), modeling.scores(model, X_te)
        thr = modeling.pick_threshold(y_val, s_val, target_recall)
        results[name] = {"val_pr_auc": modeling.evaluate(y_val, s_val, thr)["pr_auc"],
                         "test": modeling.evaluate(y_te, s_te, thr)}
        fitted[name] = (model, s_te, thr)
        t = results[name]["test"]
        print(f"{name:38s} PR-AUC {t['pr_auc']:.3f}  P {t['precision']:.3f}  "
              f"R {t['recall']:.3f}  (caught {t['tp']}, missed {t['fn']}, false alarms {t['fp']})")

    best = max(results, key=lambda n: results[n]["val_pr_auc"])
    model, s_te, thr = fitted[best]
    print(f"\nselected on validation PR-AUC: {best}  (threshold {thr:.4f})")

    ci = modeling.bootstrap_ci(y_te, s_te, thr)
    results[best]["test_95ci"] = ci
    print("95% bootstrap CI on test:", {k: [round(x, 3) for x in v] for k, v in ci.items()})

    ART.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": thr, "features": data.FEATURES, "name": best},
                ART / "model.joblib", compress=3)
    (ART / "metrics.json").write_text(json.dumps(
        {"selected": best, "target_recall": target_recall,
         "n_rows": len(df), "n_fraud": int(df[data.TARGET].sum()),
         "split": {"train": len(X_tr), "val": len(X_val), "test": len(X_te)},
         "models": results}, indent=2))

    # Small demo sample drawn from the TEST split, for the app.
    te = df.loc[X_te.index]
    sample = pd.concat([te[te[data.TARGET] == 1].sample(15, random_state=0),
                        te[te[data.TARGET] == 0].sample(85, random_state=0)])
    sample.sample(frac=1, random_state=0).to_csv(
        Path(__file__).resolve().parent / "samples" / "sample_transactions.csv", index=False)

    # Plots
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for n, (_, s, _) in fitted.items():
        if n.startswith("Baseline"):
            continue
        p, r, _ = precision_recall_curve(y_te, s)
        ax.plot(r, p, lw=2.4 if n == best else 1.4, color=PINK if n == best else None,
                label=f"{n} (AP {results[n]['test']['pr_auc']:.2f})")
    ax.axhline(y_te.mean(), color="#999", ls=":", lw=1, label="Chance level")
    ax.set(xlabel="Recall (share of fraud caught)", ylabel="Precision (share of alerts that are fraud)",
           title="Precision-recall on the held-out test set", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(ART / "pr_curve.png", dpi=150); plt.close(fig)

    t = results[best]["test"]
    cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="RdPu", norm=matplotlib.colors.LogNorm(vmin=1, vmax=cm.max()))
    for (i, j), v in np.ndenumerate(cm):
        dark_cell = v > cm.max() ** 0.5  # LogNorm: big counts get the dark colours
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13, weight="bold",
                color="white" if dark_cell else DARK)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["legit", "fraud"], yticklabels=["legit", "fraud"],
           xlabel="Predicted", ylabel="Actual", title=f"Test confusion matrix\n(threshold {thr:.3f})")
    fig.tight_layout(); fig.savefig(ART / "confusion_matrix.png", dpi=150); plt.close(fig)
    print("saved artifacts/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=data.DEFAULT_PATH)
    ap.add_argument("--target-recall", type=float, default=0.80)
    a = ap.parse_args()
    main(a.data, a.target_recall)
