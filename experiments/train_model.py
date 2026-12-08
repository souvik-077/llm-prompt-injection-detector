import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train = pd.read_csv("train_clean.csv")

vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X_train = vectorizer.fit_transform(train["clean_text"])
y_train = train["label"]

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Training accuracy:", model.score(X_train, y_train))

joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(model, "model.pkl")
print("Saved vectorizer.pkl and model.pkl")

# Show the words the model treats as strongest signs of injection
import numpy as np
words = vectorizer.get_feature_names_out()
top = np.argsort(model.coef_[0])[-15:][::-1]
print()
print("Top words/phrases pointing to PROMPT INJECTION:")
for i in top:
    print(" ", words[i])