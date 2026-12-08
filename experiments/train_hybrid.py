import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

def load(csv, name):
    df = pd.read_csv(csv).dropna(subset=["clean_text"]).reset_index(drop=True)
    df["i"] = np.arange(len(df))
    return df, np.load(f"emb_{name}.npy")

lt, E_lt = load("large_train_70.csv", "large_train")
lv, E_lv = load("large_val_15.csv", "large_val")
ltest, _ = load("large_test_15.csv", "large_test")
dtr, E_dtr = load("train_clean.csv", "deepset_train")
dte, _ = load("test_clean.csv", "deepset_test")

locked = set(ltest["clean_text"]) | set(dte["clean_text"])
lt = lt[~lt["clean_text"].isin(locked)]
lv = lv[~lv["clean_text"].isin(locked)]
dtr = dtr[~dtr["clean_text"].isin(locked)].drop_duplicates("clean_text")
d_train, d_val = train_test_split(dtr, test_size=0.15,
                                  stratify=dtr["label"], random_state=42)

train_text = list(lt["clean_text"]) + list(d_train["clean_text"])
E_train = np.vstack([E_lt[lt["i"].values], E_dtr[d_train["i"].values]])
y_train = np.concatenate([lt["label"].values, d_train["label"].values])
weights = np.concatenate([np.ones(len(lt)), np.full(len(d_train), 5)])

vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000)
T_train = vec.fit_transform(train_text)
T_lv = vec.transform(lv["clean_text"])
T_dv = vec.transform(d_val["clean_text"])
E_lv_s = E_lv[lv["i"].values]
E_dv_s = E_dtr[d_val["i"].values]
y_lv = lv["label"].values
y_dv = d_val["label"].values

print("emb scale | C   | large-val F1 | deepset-val F1 | average")
best = None
for s in [1, 2, 3]:
    X_train = hstack([T_train, csr_matrix(E_train * s)]).tocsr()
    X_lv = hstack([T_lv, csr_matrix(E_lv_s * s)]).tocsr()
    X_dv = hstack([T_dv, csr_matrix(E_dv_s * s)]).tocsr()
    for C in [1, 10, 100]:
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C)
        clf.fit(X_train, y_train, sample_weight=weights)
        f_large = f1_score(y_lv, clf.predict(X_lv))
        f_deep = f1_score(y_dv, clf.predict(X_dv))
        avg = (f_large + f_deep) / 2
        print(f"{s:<9} | {C:<3} | {f_large:.3f}        | {f_deep:.3f}          | {avg:.3f}")
        if best is None or avg > best[0]:
            best = (avg, s, C, clf)

print()
print("Best: scale =", best[1], " C =", best[2], " average F1 =", round(best[0], 3))
print("TF-IDF final model for comparison: large 0.980, deepset 0.966, average 0.973")
joblib.dump((vec, best[1], best[3]), "hybrid_model.pkl")
print("Saved hybrid_model.pkl")