import os
import numpy as np
from sklearn.pipeline import Pipeline
from features import load, make_steps

TOKENIZER, VECTORIZER = "sp2000", "tfidf"

parts = {"train": load("train"), "val": load("val"), "test": load("test")}
if os.path.exists("data/external_test.csv"):
    parts["external"] = load("external_test")

train = parts["train"]
pipe = Pipeline(make_steps(TOKENIZER, VECTORIZER, "chi2"))
pipe.fit(train["text"], train["label"])

arrays = {}
for name, part in parts.items():
    arrays[f"X_{name}"] = pipe.transform(part["text"]).toarray()
    arrays[f"y_{name}"] = part["label"].to_numpy(str)
path = f"data/features/{TOKENIZER}_{VECTORIZER}_chi2.npz"
np.savez_compressed(path, **arrays)
print("Saved", path, arrays["X_train"].shape)
