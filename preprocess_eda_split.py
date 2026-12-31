import os, re, unicodedata
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split

SEED = 42
STOPWORDS = set("""ਦਾ ਦੇ ਦੀ ਦੀਆਂ ਨੂੰ ਨੇ ਵਿੱਚ ਵਿਚ ਚ ਤੋਂ ਤੇ ਅਤੇ ਹੈ ਹਨ ਸੀ ਸਨ ਇਸ ਉਸ ਇਹ ਉਹ ਕਿ ਜੋ ਵੀ ਹੀ
ਨਾਲ ਲਈ ਵੱਲੋਂ ਵਲੋਂ ਉੱਤੇ ਉਤੇ ਪਰ ਜਾਂ ਤਾਂ ਹੋ ਹੋਇਆ ਹੋਈ ਹੋਏ ਗਿਆ ਗਈ ਗਏ ਕੀਤਾ ਕੀਤੀ ਕੀਤੇ ਕਰ ਰਿਹਾ ਰਹੀ ਰਹੇ
ਇਕ ਇੱਕ ਆਪਣੇ ਆਪਣੀ ਆਪਣਾ""".split())

def clean(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)          # invisible characters
    text = re.sub(r"https?://\S+|<[^>]+>|\bPrint\b", " ", text)
    # keep letters, combining marks (matras) and numbers; everything else becomes a space
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return " ".join(text.lower().split())

STOP = {clean(w) for w in STOPWORDS}

def prepare(df):
    df = df.copy()
    df["text"] = df["headline"].map(clean)
    df["text_nostop"] = df["text"].map(lambda t: " ".join(w for w in t.split() if w not in STOP))
    df = df[df["text"] != ""]
    n = df.groupby("text")["label"].nunique()                  # conflicts after cleaning
    df = df[df["text"].isin(n[n == 1].index)]
    return df.drop_duplicates("text").reset_index(drop=True)

def bar(table, title, ylabel, name, stacked=False):
    ax = table.plot(kind="bar", stacked=stacked, figsize=(9, 5), legend=stacked)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("")
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=200); plt.close()

def main():
    os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)

    #cleaning
    raw = pd.read_csv("dataset/punjabi_headlines_clean.csv")
    df = prepare(raw)
    print(f"Cleaning: {len(raw)} -> {len(df)} headlines")

    # 70/15/15 split
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    splits = {"train": train, "val": val, "test": test}
    for name, part in splits.items():
        part.to_csv(f"data/{name}.csv", index=False, encoding="utf-8-sig")

    # external test set
    if os.path.exists("dataset/scraped_headlines.xlsx"):
        ext = pd.read_excel("dataset/scraped_headlines.xlsx")
        ext["label"] = ext["final_label"].fillna("").astype(str).str.strip().str.title()
        ext = ext[ext["label"].isin(df["label"].unique())]
        if len(ext):
            ext = prepare(ext[["headline", "label"]])
            ext = ext[~ext["text"].isin(df["text"])]
            ext.to_csv("data/external_test.csv", index=False, encoding="utf-8-sig")
            print("External test:", ext["label"].value_counts().to_dict())
        else:
            print("Scraped file has no usable labels yet")

    # EDA
    counts = pd.DataFrame({k: v["label"].value_counts() for k, v in splits.items()})
    print(counts, "\nTotals:", {k: len(v) for k, v in splits.items()})
    bar(counts, "Class distribution by split", "Headlines", "class_distribution", stacked=True)

    words = df["text"].str.split().str.len()
    plt.figure(figsize=(9, 5))
    plt.hist(words, bins=range(1, words.max() + 2))
    plt.title("Headline length"); plt.xlabel("Words"); plt.ylabel("Headlines")
    plt.tight_layout(); plt.savefig("figures/headline_length.png", dpi=200); plt.close()
    bar(words.groupby(df["label"]).mean(), "Average length by class", "Words", "length_by_class")

    stats = df.assign(words=words, chars=df["text"].str.len()).groupby("label")[["words", "chars"]].describe()
    stats.to_csv("data/length_statistics.csv")
    vocab = Counter(w for t in train["text"] for w in t.split())
    print(f"Train vocabulary: {len(vocab)}, seen only once: {sum(c == 1 for c in vocab.values())}")

    # Freq words
    top = []
    for label, group in train.groupby("label"):
        c = Counter(w for t in group["text_nostop"] for w in t.split())
        top += [{"label": label, "word": w, "count": n} for w, n in c.most_common(12)]
    top = pd.DataFrame(top)
    top.to_csv("data/top_words.csv", index=False, encoding="utf-8-sig")
    fig = px.bar(top, x="count", y="word", facet_col="label", facet_col_wrap=3,
                 orientation="h", height=900, title="Most frequent words per class (training set)")
    fig.update_yaxes(matches=None, showticklabels=True, autorange="reversed", title="")
    fig.update_layout(margin=dict(l=90), font=dict(family="Nirmala UI, Noto Sans Gurmukhi, sans-serif"))
    fig.update_yaxes(automargin=True)
    fig.update_layout(width=1300)
    fig.update_xaxes(matches=None)
    fig.write_html("figures/top_words.html")

if __name__ == "__main__":
    main()
