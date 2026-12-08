import re
import pandas as pd

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print()
print(train.head())
print()
print("Label counts in train (0 = safe, 1 = injection):")
print(train["label"].value_counts())

def clean_text(text):
    text = str(text).lower()                    # make everything lowercase
    text = re.sub(r"http\S+", " ", text)        # remove links
    text = re.sub(r"[^a-z0-9\s]", " ", text)    # remove symbols and punctuation
    text = re.sub(r"\s+", " ", text).strip()    # collapse extra spaces
    return text

train["clean_text"] = train["text"].apply(clean_text)
test["clean_text"] = test["text"].apply(clean_text)

print()
print("Before:", train["text"].iloc[0])
print("After :", train["clean_text"].iloc[0])

train.to_csv("train_clean.csv", index=False)
test.to_csv("test_clean.csv", index=False)
print("Saved train_clean.csv and test_clean.csv")