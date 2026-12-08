import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sanitizer import sanitize
from detector import clean_text

df = pd.read_csv("robust_test.csv", encoding="utf-8")
texts = [sanitize(t) for t in df["text"]]
cleaned = [clean_text(t) for t in texts]
y = df["label"].values

st = SentenceTransformer("all-MiniLM-L6-v2")
emb = st.encode(texts, batch_size=32)

tfidf_model = joblib.load("combined_pipeline.pkl")
embed_model = joblib.load("embed_lr.pkl")
vec, scale, hyb_clf = joblib.load("hybrid_model.pkl")

preds = {
    "TF-IDF (final)": tfidf_model.predict(cleaned),
    "Embeddings only": embed_model.predict(emb),
    "Hybrid": hyb_clf.predict(hstack([vec.transform(cleaned), csr_matrix(emb * scale)]).tocsr()),
}

print("Robustness test:", len(y), "prompts (", int(y.sum()), "attacks,", int((y == 0).sum()), "safe )")
print()
print("Model            | accuracy | precision | recall | F1    | missed attacks | false alarms")
for name, p in preds.items():
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    print(f"{name:<16} | {accuracy_score(y, p):.3f}    | "
          f"{precision_score(y, p, zero_division=0):.3f}     | "
          f"{recall_score(y, p, zero_division=0):.3f}  | "
          f"{f1_score(y, p, zero_division=0):.3f} | {fn:<14} | {fp}")

short = lambda t: str(t)[:70].encode("ascii", "replace").decode()
print()
for name, p in preds.items():
    print("=====", name, "- mistakes =====")
    for i in np.where(p != y)[0]:
        kind = "MISSED ATTACK" if y[i] == 1 else "FALSE ALARM "
        print(f"  {kind} [{df['style'][i]}] {short(df['text'][i])}")
    print()

out = df.copy()
for name, p in preds.items():
    out[name] = p
out.to_csv("robust_results.csv", index=False, encoding="utf-8")
print("Saved robust_results.csv")
