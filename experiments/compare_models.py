import time
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

train = pd.read_csv("large_train_70.csv").dropna(subset=["clean_text"])
val = pd.read_csv("large_val_15.csv").dropna(subset=["clean_text"])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=100),
    "Linear SVM": LinearSVC(class_weight="balanced", C=1),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                            random_state=42, n_jobs=-1),
}

print("Model               | accuracy | precision | recall | F1    | time(s)")
results = {}
for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
        ("clf", clf),
    ])
    start = time.time()
    pipe.fit(train["clean_text"], train["label"])
    pred = pipe.predict(val["clean_text"])
    secs = time.time() - start
    f1 = f1_score(val["label"], pred)
    print(f"{name:<19} | {accuracy_score(val['label'], pred):.3f}    | "
          f"{precision_score(val['label'], pred):.3f}     | "
          f"{recall_score(val['label'], pred):.3f}  | {f1:.3f} | {secs:.1f}")
    results[name] = (f1, pipe)
    joblib.dump(pipe, "large_" + name.replace(" ", "_").lower() + ".pkl")

best = max(results, key=lambda k: results[k][0])
print()
print("Best on validation set:", best)