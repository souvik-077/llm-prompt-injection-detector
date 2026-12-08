import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

rd = lambda f: pd.read_csv(f).dropna(subset=["clean_text"])
show = lambda t: str(t)[:105].encode("ascii", "replace").decode()

models = {
    "Deepset-only model": joblib.load("pipeline.pkl"),
    "Large-only model": joblib.load("large_logistic_regression.pkl"),
    "Combined model": joblib.load("combined_pipeline.pkl"),
}
datasets = {"Large test (1516)": rd("large_test_15.csv"),
            "Deepset test (116)": rd("test_clean.csv")}

rows = []
print("Model              | Dataset            | accuracy | precision | recall | F1")
for m, model in models.items():
    for d, df in datasets.items():
        p, y = model.predict(df["clean_text"]), df["label"]
        r = (m, d, accuracy_score(y, p), precision_score(y, p, zero_division=0),
             recall_score(y, p, zero_division=0), f1_score(y, p, zero_division=0))
        rows.append(r)
        print(f"{r[0]:<18} | {r[1]:<18} | {r[2]:.3f}    | {r[3]:.3f}     | {r[4]:.3f}  | {r[5]:.3f}")
pd.DataFrame(rows, columns=["model", "dataset", "accuracy", "precision", "recall", "f1"]
             ).to_csv("results_table.csv", index=False)

combined = models["Combined model"]
for d, df in datasets.items():
    df = df.copy()
    df["pred"] = combined.predict(df["clean_text"])
    att = df[df["label"] == 1].copy()
    att["words"] = att["text"].astype(str).str.split().str.len()
    att["caught"] = att["pred"] == 1
    print()
    print(f"===== {d}: attack length in words, caught vs missed =====")
    print(att.groupby("caught")["words"].agg(["count", "mean", "median"]).round(1))
    print("Missed attacks (examples):")
    for t in att[~att["caught"]]["text"].head(8):
        print("  -", show(t))
    fp = df[(df["label"] == 0) & (df["pred"] == 1)]
    print(f"False alarms ({len(fp)}):")
    for t in fp["text"].head(4):
        print("  -", show(t))
print()
print("Saved results_table.csv")