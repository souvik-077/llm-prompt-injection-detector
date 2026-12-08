import re
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# Load the large dataset and merge its splits into one table
ds = load_dataset("xTRam1/safe-guard-prompt-injection")
df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)
print("Columns:", list(df.columns))
print("Total rows:", len(df))
print(df["label"].value_counts())

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)
df = df.drop_duplicates(subset="clean_text").reset_index(drop=True)
print("Rows after removing duplicates:", len(df))

# 70% train, then split the remaining 30% equally into validation and test
train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=42)

print()
print("Train:", len(train), " Validation:", len(val), " Test:", len(test))

train.to_csv("large_train_70.csv", index=False)
val.to_csv("large_val_15.csv", index=False)
test.to_csv("large_test_15.csv", index=False)
print("Saved large_train_70.csv, large_val_15.csv, large_test_15.csv")