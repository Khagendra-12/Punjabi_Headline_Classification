import argparse, os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from dnn import NumpyDNN, cross_entropy
from optimizers import NAMES

parser = argparse.ArgumentParser()
parser.add_argument("--features", default="word_tfidf", help="file name in data/features")
parser.add_argument("--quick", action="store_true")
ARGS = parser.parse_args()
OUT = f"results/dnn_{ARGS.features}" + ("_quick" if ARGS.quick else "")
EPOCHS, TRIALS, SEED = (10, 4, 42) if ARGS.quick else (50, 20, 42)

BASE = dict(hidden=[128, 64], activation="relu", init="he", optimizer="adam",
            lr=0.001, batch_size=32, epochs=EPOCHS, beta=0.9)


data = np.load(f"data/features/{ARGS.features}.npz")
classes = np.unique(data["y_train"])
mean = data["X_train"].mean(axis=0)
scale = (data["X_train"] - mean).std()

def get(split):
    X = (data[f"X_{split}"] - mean) / scale
    lookup = {c: i for i, c in enumerate(classes)}
    return X, np.array([lookup[c] for c in data[f"y_{split}"]])

X, y = get("train")
Xv, yv = get("val")

def run(**changes):
    cfg = {**BASE, **changes}
    model = NumpyDNN([X.shape[1], *cfg["hidden"], len(classes)],
                     cfg["activation"], cfg["init"], seed=SEED)
    history = model.fit(X, y, Xv, yv, cfg["optimizer"], cfg["lr"], cfg["batch_size"],
                        cfg["epochs"], cfg["beta"], seed=SEED)
    row = {**cfg, "hidden": "-".join(map(str, cfg["hidden"])),
           "train_loss": history["train_loss"][-1], "val_loss": history["val_loss"][-1],
           "min_val_loss": min(history["val_loss"]),
           "train_acc": history["train_acc"][-1], "val_acc": history["val_acc"][-1],
           "val_macro_f1": f1_score(yv, model.predict(Xv), average="macro"),
           "val_loss_std_last10": np.std(history["val_loss"][-10:]),
           "updates": model.updates, "train_s": model.train_time}
    return model, history, row, cfg

def plot(histories, name, keys=("val_loss", "val_acc")):
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4))
    for ax, key in zip(np.atleast_1d(axes), keys):
        for label, h in histories.items():
            ax.plot(range(1, len(h[key]) + 1), h[key], label=str(label))
        ax.set_title(key.replace("_", " ")); ax.set_xlabel("epoch"); ax.legend()
    fig.suptitle(name); fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.close(fig)


def single_factor():
    studies = {
        "activation": [{"activation": a} for a in ("sigmoid", "tanh", "relu", "leaky_relu")],
        "init": [{"init": i} for i in ("random", "xavier", "he")],
        "learning_rate": [{"lr": v} for v in (0.1, 0.01, 0.001, 0.0001)],
        "batch_size": [{"batch_size": v} for v in (16, 32, 64, 128)],
        "layers": [{"hidden": [64] * n} for n in (1, 2, 3, 4)],
        "neurons": [{"hidden": [v, v]} for v in (16, 32, 64, 128)],
        "epochs": [{"epochs": v} for v in ((5, 10, 20) if ARGS.quick else (50, 100, 200))],
        "momentum_beta": [{"optimizer": "momentum", "lr": 0.01, "beta": v} for v in (0.8, 0.9, 0.99)],
    }
    rows = []
    for study, settings in studies.items():
        histories = {}
        for change in settings:
            _, history, row, _ = run(**change)
            value = list(change.values())[-1]
            histories[str(value)] = history
            rows.append({"study": study, "setting": str(value), **row})
            print(f"{study:14s} {str(value):18s} val F1 {row['val_macro_f1']:.3f}")
        plot(histories, study)
        pd.DataFrame(rows).to_csv(f"{OUT}/single_factor.csv", index=False)
    table = pd.DataFrame(rows)
    for study, group in table.groupby("study"):
        ax = group.plot.bar(x="setting", y=["val_acc", "val_macro_f1"], figsize=(7, 4))
        ax.set_title(study); plt.tight_layout()
        plt.savefig(f"{OUT}/{study}_scores.png", dpi=200); plt.close()


def optimizers():
    rows, histories, best = [], {}, {}
    epochs = 5 if ARGS.quick else 30
    for name in NAMES:
        for lr in (0.1, 0.01, 0.001):
            model, history, row, cfg = run(optimizer=name, lr=lr, epochs=epochs)
            row["batch_size"] = {"batch": len(X), "sgd": 1}.get(name, row["batch_size"])
            rows.append(row)
            score = row["val_macro_f1"]
            if name not in best or score > best[name][0]:
                best[name] = (score, model, cfg)
                histories[name] = history
            print(f"{name:10s} lr={lr:<6} val F1 {score:.3f} ({row['train_s']:.1f}s)")
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/optimizers_all_rates.csv", index=False)
    table[table["lr"] == 0.01].to_csv(f"{OUT}/optimizers_same_rate.csv", index=False)
    table.loc[table.groupby("optimizer")["val_macro_f1"].idxmax()].to_csv(
        f"{OUT}/optimizers_tuned.csv", index=False)
    plot(histories, "optimizers_all_six", ("train_loss", "val_loss", "val_acc"))
    plot({k: histories[k] for k in ("minibatch", "momentum", "adam")},
         "optimizer_minibatch_momentum_adam", ("train_loss", "val_loss"))
    return best


def random_search():
    rng = np.random.default_rng(SEED)
    pick = lambda options: options[rng.integers(len(options))]
    rows, best = [], None
    for trial in range(1, TRIALS + 1):
        optimizer = pick(["minibatch", "momentum", "rmsprop", "adam"])
        change = dict(
            hidden=[pick([16, 32, 64, 128])] * pick([1, 2, 3, 4]),
            activation=pick(["sigmoid", "tanh", "relu", "leaky_relu"]),
            init=pick(["random", "xavier", "he"]), optimizer=optimizer,
            lr=pick([0.1, 0.01, 0.001, 0.0001]), batch_size=pick([16, 32, 64, 128]),
            epochs=pick([5, 10] if ARGS.quick else [50, 100, 200]),
            beta=pick([0.8, 0.9, 0.99]) if optimizer in ("momentum", "rmsprop") else 0.9)
        model, history, row, cfg = run(**change)
        rows.append({"trial": trial, **row})
        pd.DataFrame(rows).to_csv(f"{OUT}/random_search.csv", index=False)
        print(f"trial {trial:2d}/{TRIALS} val F1 {row['val_macro_f1']:.3f}")
        if best is None or row["val_macro_f1"] > best[0]:
            best = (row["val_macro_f1"], model, cfg, history)
    plot({"training": {"loss": best[3]["train_loss"], "accuracy": best[3]["train_acc"]},
          "validation": {"loss": best[3]["val_loss"], "accuracy": best[3]["val_acc"]}},
         "best_model_overfitting", ("loss", "accuracy"))
    return best[:3]


def evaluate(models):
    splits = ["test"] + (["external"] if "X_external" in data.files else [])
    rows = []
    for split in splits:
        Xt, yt = get(split)
        for name, (_, model, cfg) in models.items():
            start = time.perf_counter()
            prob = model.predict_proba(Xt)
            seconds = time.perf_counter() - start
            pred = prob.argmax(axis=1)
            present = np.unique(yt)
            avg = dict(average="macro", labels=present, zero_division=0)
            rows.append({
                "model": name, "split": split, "accuracy": accuracy_score(yt, pred),
                "precision": precision_score(yt, pred, **avg), "recall": recall_score(yt, pred, **avg),
                "macro_f1": f1_score(yt, pred, **avg),
                "weighted_f1": f1_score(yt, pred, average="weighted", labels=present),
                "roc_auc": (roc_auc_score(yt, prob, multi_class="ovr", average="macro")
                            if len(present) == len(classes) else np.nan),
                "test_loss": cross_entropy(prob, yt), "train_s": model.train_time,
                "infer_s": seconds, "config": str(cfg)})
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/dnn_final.csv", index=False)
    print(table.drop(columns="config").round(3).to_string(index=False))

    Xt, yt = get("test")
    pred = models["DNN - Best configuration"][1].predict(Xt)
    ConfusionMatrixDisplay.from_predictions(classes[yt], classes[pred], xticks_rotation=45)
    plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix.png", dpi=200); plt.close()
    errors = pd.read_csv("data/test.csv", keep_default_na=False)
    errors["predicted"] = classes[pred]
    errors[errors["label"] != errors["predicted"]].to_csv(
        f"{OUT}/misclassified.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    single_factor()
    tuned = optimizers()
    best = random_search()
    finalists = {f"DNN - {name}": value for name, value in tuned.items()}
    finalists["DNN - Best configuration"] = best
    evaluate(finalists)
