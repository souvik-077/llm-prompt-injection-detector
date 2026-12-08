from datasets import load_dataset

ds = load_dataset("deepset/prompt-injections")
ds["train"].to_pandas().to_csv("train.csv", index=False)
ds["test"].to_pandas().to_csv("test.csv", index=False)
print("Saved train.csv and test.csv")