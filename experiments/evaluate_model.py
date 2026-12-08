import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

test = pd.read_csv("test_clean.csv")
vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("model.pkl")

X_test = vectorizer.transform(test["clean_text"])
y_test = test["label"]
y_pred = model.predict(X_test)

print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall   :", round(recall_score(y_test, y_pred), 3))
print("F1 score :", round(f1_score(y_test, y_pred), 3))
print()
print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, y_pred))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Safe", "Prompt Injection"])
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
print()
print("Saved confusion_matrix.png")