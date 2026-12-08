import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix

train = pd.read_csv("train_clean.csv")
test = pd.read_csv("test_clean.csv")

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

params = {
    "tfidf__max_features": [5000, None],
    "clf__C": [1, 10, 100],
}

search = GridSearchCV(pipe, params, cv=5, scoring="f1")
search.fit(train["clean_text"], train["label"])

print("Best settings:", search.best_params_)
print("Best cross-validation F1:", round(search.best_score_, 3))

pred = search.predict(test["clean_text"])
print()
print(classification_report(test["label"], pred,
      target_names=["Safe", "Prompt Injection"]))
print("Confusion matrix:")
print(confusion_matrix(test["label"], pred))

joblib.dump(search.best_estimator_, "pipeline.pkl")
print()
print("Saved pipeline.pkl")