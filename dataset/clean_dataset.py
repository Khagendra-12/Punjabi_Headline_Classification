import pandas as pd

BASE = ("https://raw.githubusercontent.com/l3cube-pune/indic-nlp/main/"
        "L3Cube-IndicNews/Punjabi/SHC/Punjabi_SHC_{}.csv")
KEEP = ["Health", "Crime", "Lifestyle", "World", "Religious", "Education", "Sports", "Literature", "National"] #removed label Transwer and appointments
log = []

def step(name, df):
    log.append({"step": name, "rows": len(df)})
    print(f"{name:45s}{len(df):>7}")

# Load Split and pool
df = pd.concat([pd.read_csv(BASE.format(s)) for s in ("Train", "Valid", "Test")], ignore_index=True)
step("Pool, test/val/train", df)

df["headline"] = (df["text"].fillna("").str.replace(r"\bPrint\b", "", regex=True)
                  .str.replace(r"\s+", " ", regex=True).str.strip())
df = df.rename(columns={"labels": "label"})
df = df[(df["headline"] != "") & df["label"].notna()]
step("Removing junk/blank raws", df)

# drop multi class headlines
n = df.groupby("headline")["label"].nunique()
df = df[df["headline"].isin(n[n == 1].index)]
step("Remove conflicting labels", df)

# drop duplicate
df = df.drop_duplicates("headline")
step("Remove Duplicates", df)

# class selection
df = df[df["label"].isin(KEEP)][["headline", "label"]]
step("Remove Weak classes", df)

print(df["label"].value_counts())
df.to_excel("punjabi_headlines_clean.xlsx", index=False)
df.to_csv("punjabi_headlines_clean.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(log).to_csv("cleaning_log.csv", index=False)
