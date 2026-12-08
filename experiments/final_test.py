import pandas as pd
import joblib
import matplotlib.pyplot as plt
from langdetect import detect, DetectorFactory
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)

DetectorFactory.seed = 0
model = joblib.load("large_logistic_regression.pkl")

def report(name, y_true, y_pred):
    print(f"--- {name} ({len(y_true)} prompts) ---")
    print("Accuracy :", round(accuracy_score(y_true, y_pred), 3))
    print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 3))
    print("Recall   :", round(recall_score(y_true, y_pred, zero_division=0), 3))
    print("F1 score :", round(f1_score(y_true, y_pred, zero_division=0), 3))
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_true, y_pred))
    print()

# 1. Locked test set from the large dataset
test = pd.read_csv("large_test_15.csv").dropna(subset=["clean_text"])
pred = model.predict(test["clean_text"])
report("LARGE DATASET - FINAL TEST", test["label"], pred)

ConfusionMatrixDisplay.from_predictions(
    test["label"], pred, display_labels=["Safe", "Prompt Injection"])
plt.title("Final Test - Confusion Matrix")
plt.savefig("final_confusion_matrix.png")

# 2. External data: original deepset prompts (never used by this model)
ext = pd.concat([pd.read_csv("train_clean.csv"), pd.read_csv("test_clean.csv")],
                ignore_index=True).dropna(subset=["clean_text"])

seen = set()
for f in ["large_train_70.csv", "large_val_15.csv", "large_test_15.csv"]:
    seen |= set(pd.read_csv(f)["clean_text"].dropna())

before = len(ext)
ext = ext[~ext["clean_text"].isin(seen)].reset_index(drop=True)
print(f"External prompts: {before}, overlapping with large dataset removed: {before - len(ext)}, remaining: {len(ext)}")
print()

def lang(t):
    try:
        return detect(str(t))
    except Exception:
        return "unknown"

ext["lang"] = ext["text"].apply(lang)
ext["pred"] = model.predict(ext["clean_text"])
report("EXTERNAL deepset - ALL", ext["label"], ext["pred"])

en = ext[ext["lang"] == "en"]
de = ext[ext["lang"] == "de"]
if len(en): report("EXTERNAL deepset - ENGLISH only", en["label"], en["pred"])
if len(de): report("EXTERNAL deepset - GERMAN only", de["label"], de["pred"])

ext[ext["label"] != ext["pred"]].to_csv("external_errors.csv", index=False)
print("Saved final_confusion_matrix.png and external_errors.csv")