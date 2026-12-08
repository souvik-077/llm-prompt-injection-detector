import re
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sanitizer import sanitize

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def counts(p, y, tw, tb):
    allow, block = p < tw, p >= tb
    hold = ~allow & ~block
    return dict(missed=int((allow & (y == 1)).sum()), safe_blocked=int((block & (y == 0)).sum()),
                safe_held=int((hold & (y == 0)).sum()), attack_held=int((hold & (y == 1)).sum()))

def cost(c, n, cm, cb, ch):
    return (cm * c["missed"] + cb * c["safe_blocked"] + ch * (c["safe_held"] + c["attack_held"])) / n

rd = lambda f: pd.read_csv(f).dropna(subset=["clean_text"]).reset_index(drop=True)
lv, ltest = rd("large_val_15.csv"), rd("large_test_15.csv")
dtr, dte = rd("train_clean.csv"), rd("test_clean.csv")
locked = set(ltest["clean_text"]) | set(dte["clean_text"])
lv = lv[~lv["clean_text"].isin(locked)]
dtr = dtr[~dtr["clean_text"].isin(locked)].drop_duplicates("clean_text")
_, d_val = train_test_split(dtr, test_size=0.15, stratify=dtr["label"], random_state=42)
rb = pd.read_csv("robust_test.csv", encoding="utf-8")
rb_text = [clean_text(sanitize(t)) for t in rb["text"]]

pipe = joblib.load("char_pipeline.pkl")
prob = lambda texts: pipe.predict_proba(texts)[:, 1]

# ---- Part 1: current pair vs chosen pair on locked test sets (measuring only) ----
pairs = {"CURRENT 0.50/0.85": (0.50, 0.85), "CHOSEN  0.30/0.60": (0.30, 0.60)}
tests = {
    "Large test (locked)": (prob(ltest["clean_text"]), ltest["label"].values),
    "Deepset test (locked)": (prob(dte["clean_text"]), dte["label"].values),
    "Robustness set": (prob(rb_text), rb["label"].values),
}
print("PART 1: thresholds on test data (chosen on validation only)")
for name, (p, y) in tests.items():
    print(f"{name} ({len(y)} prompts)")
    for pn, (tw, tb) in pairs.items():
        c = counts(p, y, tw, tb)
        print(f"  {pn}: attacks allowed through {c['missed']}, safe blocked {c['safe_blocked']}, "
              f"safe held {c['safe_held']}, attacks held {c['attack_held']}")

# ---- Part 2: does the best pair depend on the costs? (validation only, wider grid) ----
val_sets = [(prob(lv["clean_text"]), lv["label"].values), (prob(d_val["clean_text"]), d_val["label"].values)]
grid = [(round(w, 2), round(b, 2)) for w in np.arange(0.05, 0.61, 0.05)
        for b in np.arange(0.35, 0.991, 0.05) if w < b]
print()
print("PART 2: best pair for different cost settings (validation sets, grid block 0.35 to 0.99)")
print("missed | blocked | held | best warn / block")
for cm, cb, ch in [(5, 3, 1), (10, 3, 1), (20, 3, 1), (10, 5, 1), (10, 1, 1)]:
    best = min(grid, key=lambda g: np.mean([cost(counts(p, y, g[0], g[1]), len(y), cm, cb, ch)
                                            for p, y in val_sets]))
    print(f"{cm:<6} | {cb:<7} | {ch:<4} | {best[0]:.2f} / {best[1]:.2f}")
