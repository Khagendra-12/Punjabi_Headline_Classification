import argparse, ast, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from dnn import NumpyDNN

parser = argparse.ArgumentParser()
parser.add_argument("--features", default="word_tfidf")
ARGS = parser.parse_args()
OUT = f"results/dnn_{ARGS.features}"

data = np.load(f"data/features/{ARGS.features}.npz")
classes = np.unique(data["y_train"])
mean = data["X_train"].mean(axis=0)
scale = (data["X_train"] - mean).std()

def get(split):
    lookup = {c: i for i, c in enumerate(classes)}
    return (data[f"X_{split}"] - mean) / scale, np.array([lookup[c] for c in data[f"y_{split}"]])

X, y = get("train")
Xv, yv = get("val")

final = pd.read_csv(f"{OUT}/dnn_final.csv")
BEST = ast.literal_eval(final[final["model"] == "DNN - Best configuration"]["config"].iloc[0])
BEST["epochs"] = max(BEST["epochs"], 50)

def run(reg):
    model = NumpyDNN([X.shape[1], *BEST["hidden"], len(classes)], BEST["activation"], BEST["init"],
                     l1=reg.get("l1", 0), l2=reg.get("l2", 0), dropout=reg.get("dropout", 0), seed=42)
    h = model.fit(X, y, Xv, yv, BEST["optimizer"], BEST["lr"], BEST["batch_size"], BEST["epochs"],
                  BEST["beta"], patience=reg.get("patience"), seed=42)
    train_acc = np.mean(model.predict(X) == y)
    val_pred = model.predict(Xv)
    val_prob = model.predict_proba(Xv)[np.arange(len(yv)), yv]
    return h, {"train_acc": train_acc, "val_acc": np.mean(val_pred == yv),
               "val_loss": -np.mean(np.log(np.clip(val_prob, 1e-12, 1))),
               "val_macro_f1": f1_score(yv, val_pred, average="macro"),
               "acc_gap": train_acc - np.mean(val_pred == yv),
               "epochs_run": len(h["val_loss"]), "train_s": model.train_time}

rows, histories, configs = [], {}, {}

def record(name, reg):
    histories[name], scores = run(reg)
    configs[name] = reg
    rows.append({"experiment": name, **reg, **scores})
    print(f"{name:28s} val F1 {scores['val_macro_f1']:.3f}  gap {scores['acc_gap']:.3f}")
    return scores["val_macro_f1"]

def best_of(key, values):
    scores = {v: record(f"{key}={v}", {key: v}) for v in values}
    return max(scores, key=scores.get)

record("No regularization", {})
l1 = best_of("l1", [0.01, 0.1, 1.0])
l2 = best_of("l2", [0.1, 1.0, 10.0])
drop = best_of("dropout", [0.2, 0.3, 0.5])
record("Early stopping", {"patience": 8})
record("Combined", {"l2": l2, "dropout": drop, "patience": 8})
record("Heavy (underfitting)", {"l2": 100.0, "dropout": 0.75})

table = pd.DataFrame(rows)
table.to_csv(f"{OUT}/regularization.csv", index=False)
usable = table[~table["experiment"].isin(["No regularization", "Heavy (underfitting)"])]
chosen = usable.loc[usable["val_macro_f1"].idxmax(), "experiment"]
with open(f"{OUT}/regularized_config.json", "w") as f:
    json.dump({**BEST, "reg": configs[chosen]}, f)
print("Chosen on validation:", chosen)

def curves(names, filename):
    fig, axes = plt.subplots(2, len(names), figsize=(5 * len(names), 7), squeeze=False)
    for col, name in enumerate(names):
        for row, metric in enumerate(("loss", "acc")):
            for split in ("train", "val"):
                axes[row][col].plot(histories[name][f"{split}_{metric}"], label=split)
            axes[row][col].set_title(f"{name}: {metric}")
            axes[row][col].set_xlabel("epoch"); axes[row][col].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/{filename}.png", dpi=200); plt.close()

curves(["No regularization", chosen], "before_after_regularization")
curves(["No regularization", chosen, "Heavy (underfitting)"], "overfit_goodfit_underfit")
table.set_index("experiment")[["val_acc", "val_macro_f1", "acc_gap"]].plot.bar(figsize=(12, 5))
plt.tight_layout(); plt.savefig(f"{OUT}/regularization_comparison.png", dpi=200); plt.close()
