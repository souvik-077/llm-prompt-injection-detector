import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

rd = lambda f: pd.read_csv(f).dropna(subset=["clean_text"]).reset_index(drop=True)
lt, lv, ltest = rd("large_train_70.csv"), rd("large_val_15.csv"), rd("large_test_15.csv")
dtr, dte = rd("train_clean.csv"), rd("test_clean.csv")

# Same exclusions and split as the other final models
locked = set(ltest["clean_text"]) | set(dte["clean_text"])
lt = lt[~lt["clean_text"].isin(locked)]
lv = lv[~lv["clean_text"].isin(locked)]
dtr = dtr[~dtr["clean_text"].isin(locked)].drop_duplicates("clean_text")
d_train, d_val = train_test_split(dtr, test_size=0.15, stratify=dtr["label"], random_state=42)

train = pd.concat([lt, d_train], ignore_index=True)
print("Training prompts:", len(train), "(large:", len(lt), " deepset:", len(d_train), ")")
print("Validation: large", len(lv), " deepset", len(d_val))
print()
print("C   | deepset weight | large-val F1 | deepset-val F1 | average")

best = None
for C in [1, 10, 100]:
    for w in [5, 10]:
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=30000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=100000)),
        ])
        pipe = Pipeline([
            ("tfidf", features),
            ("clf", LogisticRegression(solver="liblinear", class_weight="balanced", C=C)),
        ])
        weights = np.concatenate([np.ones(len(lt)), np.full(len(d_train), w)])
        pipe.fit(train["clean_text"], train["label"], clf__sample_weight=weights)
        f_large = f1_score(lv["label"], pipe.predict(lv["clean_text"]))
        f_deep = f1_score(d_val["label"], pipe.predict(d_val["clean_text"]))
        avg = (f_large + f_deep) / 2
        print(f"{C:<3} | {w:<14} | {f_large:.3f}        | {f_deep:.3f}          | {avg:.3f}")
        if best is None or avg > best[0]:
            best = (avg, C, w, pipe)

print()
print("Best settings: C =", best[1], " deepset weight =", best[2], " average F1 =", round(best[0], 3))
print("TF-IDF final model for comparison: large 0.980, deepset 0.966, average 0.973")
joblib.dump(best[3], "char_pipeline.pkl")
print("Saved char_pipeline.pkl")
