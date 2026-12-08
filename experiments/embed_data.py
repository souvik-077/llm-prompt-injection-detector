import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sanitizer import sanitize

model = SentenceTransformer("all-MiniLM-L6-v2")

files = {
    "large_train": "large_train_70.csv",
    "large_val": "large_val_15.csv",
    "large_test": "large_test_15.csv",
    "deepset_train": "train_clean.csv",
    "deepset_test": "test_clean.csv",
}

for name, path in files.items():
    df = pd.read_csv(path).dropna(subset=["clean_text"])
    texts = [sanitize(t) for t in df["text"]]
    print(f"Embedding {name}: {len(texts)} prompts ...")
    emb = model.encode(texts, batch_size=64, show_progress_bar=True)
    np.save(f"emb_{name}.npy", emb)
    np.save(f"lab_{name}.npy", df["label"].values)
    print("  saved", emb.shape)

print("Done.")