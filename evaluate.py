import argparse, ast, json, os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from dnn import NumpyDNN
from features import load
from ml_models import build

parser = argparse.ArgumentParser()
parser.add_argument("--features", default="word_tfidf")
ARGS = parser.parse_args()
DNN = f"results/dnn_{ARGS.features}"
OUT = "results/final"
os.makedirs(OUT, exist_ok=True)

train = load("train")
classes = np.unique(train["label"])
text = {"test": load("test")}
if os.path.exists("data/external_test.csv"):
    text["external"] = load("external_test")
val_labels = load("val")["label"]
rows, predictions = [], {}

def score(name, family, split, truth, prob, train_s, infer_s, val_f1):
    truth = np.asarray(truth)
    pred = classes[prob.argmax(axis=1)]
    present = np.unique(truth)
    avg = dict(labels=present, average="macro", zero_division=0)
    rows.append({"model": name, "family": family, "split": split, "val_macro_f1": val_f1,
                 "accuracy": accuracy_score(truth, pred),
                 "precision": precision_score(truth, pred, **avg),
                 "recall": recall_score(truth, pred, **avg),
                 "macro_f1": f1_score(truth, pred, **avg),
                 "weighted_f1": f1_score(truth, pred, labels=present, average="weighted", zero_division=0),
                 "roc_auc": (roc_auc_score(truth, prob, multi_class="ovr", average="macro", labels=classes)
                             if len(present) == len(classes) else np.nan),
                 "train_s": train_s, "infer_s": infer_s})
    predictions[(name, split)] = pred


for _, r in pd.read_csv("results/ml_best.csv", keep_default_na=False).iterrows():
    model = build(r["tokenizer"], r["vectorizer"], r["reducer"], r["model"], train)
    model.set_params(**ast.literal_eval(r["params"]))
    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    train_s = time.perf_counter() - start
    for split, part in text.items():
        start = time.perf_counter()
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(part["text"])
        else:
            prob = softmax(model.decision_function(part["text"]), axis=1)
        score(r["model"], "ML", split, part["label"], prob, train_s,
              time.perf_counter() - start, r["val_macro_f1"])


data = np.load(f"data/features/{ARGS.features}.npz")
mean = data["X_train"].mean(axis=0)
scale = (data["X_train"] - mean).std()
lookup = {c: i for i, c in enumerate(classes)}

def get(split):
    return (data[f"X_{split}"] - mean) / scale, np.array([lookup[c] for c in data[f"y_{split}"]])

X, y = get("train")
Xv, yv = get("val")

def run_dnn(name, cfg, reg=None):
    reg = reg or {}
    model = NumpyDNN([X.shape[1], *cfg["hidden"], len(classes)], cfg["activation"], cfg["init"],
                     l1=reg.get("l1", 0), l2=reg.get("l2", 0), dropout=reg.get("dropout", 0), seed=42)
    model.fit(X, y, Xv, yv, cfg["optimizer"], cfg["lr"], cfg["batch_size"], cfg["epochs"],
              cfg["beta"], patience=reg.get("patience"), seed=42)
    val_f1 = f1_score(val_labels, classes[model.predict(Xv)], average="macro")
    for split in text:
        if f"X_{split}" not in data.files:
            raise SystemExit("External features are missing: run features.py again")
        Xt, _ = get(split)
        start = time.perf_counter()
        prob = model.predict_proba(Xt)
        score(name, "DNN", split, data[f"y_{split}"], prob, model.train_time,
              time.perf_counter() - start, val_f1)

final = pd.read_csv(f"{DNN}/dnn_final.csv")
for _, r in final[final["split"] == "test"].iterrows():
    run_dnn(r["model"], ast.literal_eval(r["config"]))
with open(f"{DNN}/regularized_config.json") as f:
    regularized = json.load(f)
run_dnn("DNN - Best regularized", regularized, regularized["reg"])


table = pd.DataFrame(rows)
table.to_csv(f"{OUT}/all_models.csv", index=False)
print(table.round(3).to_string(index=False))

for (name, split), pred in predictions.items():
    ConfusionMatrixDisplay.from_predictions(text[split]["label"], pred, xticks_rotation=45)
    plt.title(f"{name} ({split})"); plt.tight_layout()
    plt.savefig(f"{OUT}/cm_{name.replace(' ', '_')}_{split}.png", dpi=200); plt.close()

for split, group in table.groupby("split"):
    group = group.set_index("model")
    for columns, filename in ((["accuracy", "macro_f1", "weighted_f1"], "performance"),
                              (["train_s"], "training_time")):
        group[columns].plot.bar(figsize=(12, 5))
        plt.title(f"ML vs DNN: {filename} ({split})"); plt.tight_layout()
        plt.savefig(f"{OUT}/{filename}_{split}.png", dpi=200); plt.close()


best = [table[table["family"] == f].sort_values("val_macro_f1").iloc[-1]["model"] for f in ("ML", "DNN")]
for split, part in text.items():
    per_class = {}
    for name in best:
        out = part[["headline", "label"]].copy()
        out["predicted"] = predictions[(name, split)]
        wrong = out[out["label"] != out["predicted"]]
        tag = f"{name.replace(' ', '_')}_{split}"
        wrong.to_csv(f"{OUT}/errors_{tag}.csv", index=False, encoding="utf-8-sig")
        wrong.value_counts(["label", "predicted"]).head(10).rename("count").to_csv(
            f"{OUT}/confused_pairs_{tag}.csv")
        present = np.unique(out["label"])
        per_class[name] = pd.Series(f1_score(out["label"], out["predicted"], labels=present,
                                             average=None, zero_division=0), index=present)
        length = part["text"].str.split().str.len()
        is_wrong = out["label"] != out["predicted"]
        print(f"{name} ({split}): {is_wrong.sum()} errors, mean words wrong "
              f"{length[is_wrong].mean():.1f} vs correct {length[~is_wrong].mean():.1f}")
    pd.DataFrame(per_class).plot.bar(figsize=(10, 5))
    plt.title(f"Per-class F1 ({split})"); plt.tight_layout()
    plt.savefig(f"{OUT}/per_class_f1_{split}.png", dpi=200); plt.close()
