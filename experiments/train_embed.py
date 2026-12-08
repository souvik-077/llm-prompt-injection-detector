import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

def load(csv, name):
    df = pd.read_csv(csv).dropna(subset=["clean_text"]).reset_index(drop=True)
    df["i"] = np.arange(len(df))
    return df, np.load(f"emb_{name}.npy")

lt, E_lt = load("large_train_70.csv", "large_train")
lv, E_lv = load("large_val_15.csv", "large_val")
ltest, _ = load("large_test_15.csv", "large_test")
dtr, E_dtr = load("train_clean.csv", "deepset_train")
dte, _ = load("test_clean.csv", "deepset_test")

# Same exclusions and split as the TF-IDF final model
locked = set(ltest["clean_text"]) | set(dte["clean_text"])
lt = lt[~lt["clean_text"].isin(locked)]
lv = lv[~lv["clean_text"].isin(locked)]
dtr = dtr[~dtr["clean_text"].isin(locked)].drop_duplicates("clean_text")
d_train, d_val = train_test_split(dtr, test_size=0.15, stratify=dtr["label"], random_state=42)

X_large = E_lt[lt["i"].values]
X_deep = E_dtr[d_train["i"].values]
X_train = np.vstack([X_large, X_deep])
y_train = np.concatenate([lt["label"].values, d_train["label"].values])

X_lv, y_lv = E_lv[lv["i"].values], lv["label"].values
X_dv, y_dv = E_dtr[d_val["i"].values], d_val["label"].values

print("Training prompts:", len(y_train), "(large:", len(lt), " deepset:", len(d_train), ")")
print("Validation: large", len(y_lv), " deepset", len(y_dv))
print()
print("C    | deepset weight | large-val F1 | deepset-val F1 | average")

best = None
for C in [1, 10, 100, 1000]:
    for w in [1, 5, 10]:
        weights = np.concatenate([np.ones(len(lt)), np.full(len(d_train), w)])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C)
        clf.fit(X_train, y_train, sample_weight=weights)
        f_large = f1_score(y_lv, clf.predict(X_lv))
        f_deep = f1_score(y_dv, clf.predict(X_dv))
        avg = (f_large + f_deep) / 2
        print(f"{C:<4} | {w:<14} | {f_large:.3f}        | {f_deep:.3f}          | {avg:.3f}")
        if best is None or avg > best[0]:
            best = (avg, C, w, clf)

print()
print("Best settings: C =", best[1], " deepset weight =", best[2], " average F1 =", round(best[0], 3))
print("(TF-IDF final model for comparison: average F1 = 0.973)")
joblib.dump(best[3], "embed_lr.pkl")
print("Saved embed_lr.pkl")