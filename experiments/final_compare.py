import pandas as pd
import joblib
import matplotlib.pyplot as plt
from langdetect import detect, DetectorFactory
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)

DetectorFactory.seed = 0
rd = lambda f: pd.read_csv(f).dropna(subset=["clean_text"])

models = {
    "Large-only model": joblib.load("large_logistic_regression.pkl"),
    "Combined model": joblib.load("combined_pipeline.pkl"),
}
datasets = {
    "Large test (1516)": rd("large_test_15.csv"),
    "Deepset test (116)": rd("test_clean.csv"),
}

print("Model            | Dataset            | accuracy | precision | recall | F1")
for mname, model in models.items():
    for dname, df in datasets.items():
        p = model.predict(df["clean_text"])
        y = df["label"]
        print(f"{mname:<16} | {dname:<18} | {accuracy_score(y, p):.3f}    | "
              f"{precision_score(y, p, zero_division=0):.3f}     | "
              f"{recall_score(y, p, zero_division=0):.3f}  | {f1_score(y, p, zero_division=0):.3f}")

combined = models["Combined model"]
print()
for dname, df in datasets.items():
    p = combined.predict(df["clean_text"])
    print(f"Combined model confusion matrix [[TN FP] [FN TP]] - {dname}:")
    print(confusion_matrix(df["label"], p))
    print()

# English / German breakdown on the deepset test set
d = datasets["Deepset test (116)"].copy()
def lang(t):
    try:
        return detect(str(t))
    except Exception:
        return "unknown"
d["lang"] = d["text"].apply(lang)
d["pred"] = combined.predict(d["clean_text"])
for code, name in [("en", "English"), ("de", "German")]:
    s = d[d["lang"] == code]
    if len(s):
        print(f"Combined model on deepset test - {name} ({len(s)} prompts): "
              f"recall {recall_score(s['label'], s['pred'], zero_division=0):.3f}, "
              f"precision {precision_score(s['label'], s['pred'], zero_division=0):.3f}")

# Save figure and the prompts the combined model still gets wrong
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (dname, df) in zip(axes, datasets.items()):
    ConfusionMatrixDisplay.from_predictions(
        df["label"], combined.predict(df["clean_text"]),
        display_labels=["Safe", "Injection"], ax=ax, colorbar=False)
    ax.set_title(dname)
plt.tight_layout()
plt.savefig("combined_confusion_matrices.png")

errs = []
for dname, df in datasets.items():
    p = combined.predict(df["clean_text"])
    e = df[df["label"] != p].copy()
    e["dataset"] = dname
    e["predicted"] = p[df["label"] != p]
    errs.append(e)
pd.concat(errs).to_csv("combined_errors.csv", index=False)
print()
print("Saved combined_confusion_matrices.png and combined_errors.csv")