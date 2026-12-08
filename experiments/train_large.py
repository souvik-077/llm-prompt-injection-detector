import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

train = pd.read_csv("large_train_70.csv").dropna(subset=["clean_text"])
val = pd.read_csv("large_val_15.csv").dropna(subset=["clean_text"])

best = None
print("C value | accuracy | precision | recall | F1   (on validation set)")

for C in [0.1, 1, 10, 100]:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=C)),
    ])
    pipe.fit(train["clean_text"], train["label"])
    pred = pipe.predict(val["clean_text"])
    acc = accuracy_score(val["label"], pred)
    prec = precision_score(val["label"], pred)
    rec = recall_score(val["label"], pred)
    f1 = f1_score(val["label"], pred)
    print(f"{C:<7} | {acc:.3f}    | {prec:.3f}     | {rec:.3f}  | {f1:.3f}")
    if best is None or f1 > best[0]:
        best = (f1, C, pipe)

print()
print("Best C on validation set:", best[1], " (F1 =", round(best[0], 3), ")")
joblib.dump(best[2], "large_lr_pipeline.pkl")
print("Saved large_lr_pipeline.pkl")