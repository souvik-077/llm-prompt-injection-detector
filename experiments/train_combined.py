import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

rd = lambda f: pd.read_csv(f).dropna(subset=["clean_text"])
lt, lv, ltest = rd("large_train_70.csv"), rd("large_val_15.csv"), rd("large_test_15.csv")
dtr, dte = rd("train_clean.csv"), rd("test_clean.csv")

# Keep locked test prompts out of every training/validation set
locked = set(ltest["clean_text"]) | set(dte["clean_text"])
lt = lt[~lt["clean_text"].isin(locked)]
lv = lv[~lv["clean_text"].isin(locked)]
dtr = dtr[~dtr["clean_text"].isin(locked)].drop_duplicates("clean_text")

# Hold out 15% of deepset training data as its own validation set
d_train, d_val = train_test_split(dtr, test_size=0.15, stratify=dtr["label"], random_state=42)

train = pd.concat([lt, d_train], ignore_index=True)
print("Training prompts:", len(train), "(large:", len(lt), " deepset:", len(d_train), ")")
print("Validation: large", len(lv), " deepset", len(d_val))
print()

vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000)
X_train = vec.fit_transform(train["clean_text"])
X_lv = vec.transform(lv["clean_text"])
X_dv = vec.transform(d_val["clean_text"])

print("C   | deepset weight | large-val F1 | deepset-val F1 | average")
best = None
for C in [1, 10, 100]:
    for w in [1, 5, 10]:
        weights = [1] * len(lt) + [w] * len(d_train)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=C)
        clf.fit(X_train, train["label"], sample_weight=weights)
        f_large = f1_score(lv["label"], clf.predict(X_lv))
        f_deep = f1_score(d_val["label"], clf.predict(X_dv))
        avg = (f_large + f_deep) / 2
        print(f"{C:<3} | {w:<14} | {f_large:.3f}        | {f_deep:.3f}          | {avg:.3f}")
        if best is None or avg > best[0]:
            best = (avg, C, w, clf)

print()
print("Best settings: C =", best[1], " deepset weight =", best[2], " average F1 =", round(best[0], 3))
joblib.dump(Pipeline([("tfidf", vec), ("clf", best[3])]), "combined_pipeline.pkl")
print("Saved combined_pipeline.pkl")