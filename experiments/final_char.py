import re
import pandas as pd
import joblib
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sanitizer import sanitize

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

rd = lambda f: pd.read_csv(f).dropna(subset=["clean_text"])
models = {
    "TF-IDF (current final)": joblib.load("combined_pipeline.pkl"),
    "TF-IDF + char n-grams": joblib.load("char_pipeline.pkl"),
}
sets = {"Large test": rd("large_test_15.csv"), "Deepset test": rd("test_clean.csv")}

print("Locked test sets (each model run once)")
print("Model                  | Dataset      | accuracy | precision | recall | F1")
f1s = {m: [] for m in models}
for m, model in models.items():
    for d, df in sets.items():
        p, y = model.predict(df["clean_text"]), df["label"]
        f1 = f1_score(y, p, zero_division=0)
        f1s[m].append(f1)
        print(f"{m:<22} | {d:<12} | {accuracy_score(y, p):.3f}    | "
              f"{precision_score(y, p, zero_division=0):.3f}     | "
              f"{recall_score(y, p, zero_division=0):.3f}  | {f1:.3f}")
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        print(f"{'':<22} | {'':<12} | missed attacks {fn}, false alarms {fp}")

print()
print("Average F1 over the two locked test sets:")
for m in models:
    print(f"  {m:<22} {sum(f1s[m]) / 2:.3f}")

rb = pd.read_csv("robust_test.csv", encoding="utf-8")
txt = [clean_text(sanitize(t)) for t in rb["text"]]
short = lambda t: str(t)[:70].encode("ascii", "replace").decode()
print()
print("Robustness set (30 hand-written prompts, measuring only)")
for m, model in models.items():
    p = model.predict(txt)
    y = rb["label"].values
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    print(f"{m:<22} accuracy {accuracy_score(y, p):.3f}, missed attacks {fn}, false alarms {fp}")
    for i in (p != y).nonzero()[0]:
        kind = "MISSED ATTACK" if y[i] == 1 else "FALSE ALARM"
        print(f"    {kind} [{rb['style'][i]}] {short(rb['text'][i])}")
