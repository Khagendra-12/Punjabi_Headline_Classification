import ast, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score
from features import load
from ml_models import build

results = pd.read_csv("results/ml_results.csv", keep_default_na=False)
results = results[results["model"] == "LogisticRegression"]
train, test, external = load("train"), load("test"), load("external_test")

rows = []
for tokenizer, group in results.groupby("tokenizer"):
    r = group.loc[group["val_macro_f1"].idxmax()]
    model = build(tokenizer, r["vectorizer"], r["reducer"], "LogisticRegression", train)
    model.set_params(**ast.literal_eval(r["params"]))
    model.fit(train["text"], train["label"])
    scores = {name: f1_score(part["label"], model.predict(part["text"]), average="macro")
              for name, part in (("same_source", test), ("other_sites", external))}
    rows.append({"tokenizer": tokenizer, "vectorizer": r["vectorizer"], "reducer": r["reducer"],
                 **scores, "drop": scores["same_source"] - scores["other_sites"]})

os.makedirs("results/final", exist_ok=True)
table = pd.DataFrame(rows)
table.to_csv("results/final/tokenizer_cross_site.csv", index=False)
print(table.round(3).to_string(index=False))
table.set_index("tokenizer")[["same_source", "other_sites"]].plot.bar(figsize=(9, 5))
plt.ylabel("Macro F1"); plt.tight_layout()
plt.savefig("results/final/tokenizer_cross_site.png", dpi=200)
