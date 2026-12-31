import os, unicodedata
import numpy as np
import pandas as pd
import sentencepiece as spm
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2

SEED = 42
TOKENIZERS = ["word", "char", "akshara", "sp1000", "sp2000", "sp4000"]
VECTORIZERS = ["bow", "tfidf"]
REDUCERS = ["none", "chi2", "svd"]
MAX_FEATURES, CHI2_K, SVD_DIM = 5000, 2000, 300
VIRAMA = "\u0a4d"

def load(name):
    return pd.read_csv(f"data/{name}.csv", keep_default_na=False)

def aksharas(word):
    out = []
    for c in word:
        if out and (unicodedata.category(c)[0] == "M" or out[-1].endswith(VIRAMA)):
            out[-1] += c
        else:
            out.append(c)
    return out

def ngrams(tokens, low, high):
    return [" ".join(tokens[i:i + n]) for n in range(low, high + 1)
            for i in range(len(tokens) - n + 1)]

class Analyzer:
    def __init__(self, kind):
        self.kind, self._sp = kind, None

    def __getstate__(self):
        return {"kind": self.kind, "_sp": None}

    def __call__(self, text):
        if self.kind == "word":
            return ngrams(text.split(), 1, 2)
        if self.kind == "char":
            return [g for w in text.split() for g in
                    (f" {w} "[i:i + n] for n in range(2, 6) for i in range(len(w) + 3 - n))]
        if self.kind == "akshara":
            return [g for w in text.split() for g in ngrams(["<", *aksharas(w), ">"], 1, 3)
                    if g not in ("<", ">")]
        if self._sp is None:
            self._sp = spm.SentencePieceProcessor(model_file=f"models/{self.kind}.model")
        return ngrams(self._sp.encode(text, out_type=str), 1, 2)

def train_sentencepiece(texts):
    os.makedirs("models", exist_ok=True)
    with open("models/sp_train.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(texts))
    for name in (t for t in TOKENIZERS if t.startswith("sp")):
        spm.SentencePieceTrainer.train(
            input="models/sp_train.txt", model_prefix=f"models/{name}",
            vocab_size=int(name[2:]), model_type="unigram", character_coverage=1.0,
            hard_vocab_limit=False, minloglevel=2)

def make_steps(tokenizer, vectorizer, reducer, n_features=None):
    cls = TfidfVectorizer if vectorizer == "tfidf" else CountVectorizer
    extra = {"sublinear_tf": True} if vectorizer == "tfidf" else {}
    steps = [("vec", cls(analyzer=Analyzer(tokenizer), max_features=MAX_FEATURES, **extra))]
    if reducer == "chi2":
        steps.append(("reduce", SelectKBest(chi2, k=min(CHI2_K, n_features or CHI2_K))))
    elif reducer == "svd":
        steps.append(("reduce", TruncatedSVD(n_components=SVD_DIM, random_state=SEED)))
    return steps

def main():
    train, val, test = load("train"), load("val"), load("test")
    train_sentencepiece(train["text"])
    parts = {"train": train, "val": val, "test": test}
    if os.path.exists("data/external_test.csv"):
        parts["external"] = load("external_test")
    os.makedirs("data/features", exist_ok=True)
    summary = []
    for tok in TOKENIZERS:
        analyze = Analyzer(tok)
        vocab = {g for t in train["text"] for g in analyze(t)}
        test_grams = [g for t in test["text"] for g in analyze(t)]
        for vec in VECTORIZERS:
            (_, v), (_, svd) = make_steps(tok, vec, "svd")
            X = svd.fit_transform(v.fit_transform(train["text"]))
            arrays = {"X_train": X, "y_train": train["label"].to_numpy(str)}
            for name, part in parts.items():
                if name != "train":
                    arrays[f"X_{name}"] = svd.transform(v.transform(part["text"]))
                    arrays[f"y_{name}"] = part["label"].to_numpy(str)
            np.savez_compressed(f"data/features/{tok}_{vec}.npz", **arrays)
            summary.append({"tokenizer": tok, "vectorizer": vec, "full_vocabulary": len(vocab),
                            "features_used": len(v.vocabulary_),
                            "unseen_test_share": np.mean([g not in vocab for g in test_grams]),
                            "svd_variance": svd.explained_variance_ratio_.sum()})
    out = pd.DataFrame(summary)
    out.to_csv("data/feature_summary.csv", index=False)
    print(out.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
