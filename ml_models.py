import os, time, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from features import REDUCERS, SEED, TOKENIZERS, VECTORIZERS, load, make_steps

warnings.filterwarnings("ignore")
RESULTS = "results/ml_results.csv"
MODELS = {
    "KNN": (KNeighborsClassifier(metric="cosine"), {"n_neighbors": [5, 11, 21], "weights": ["uniform", "distance"]}),
    "DecisionTree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED), {"max_depth": [20, 50, None], "min_samples_leaf": [1, 5]}),
    "RandomForest": (RandomForestClassifier(class_weight="balanced", random_state=SEED), {"n_estimators": [200], "min_samples_leaf": [1, 3]}),
    "NaiveBayes": (MultinomialNB(), {"alpha": [0.1, 0.5, 1.0]}),
    "LogisticRegression": (LogisticRegression(class_weight="balanced", max_iter=2000), {"C": [0.3, 1, 3, 10]}),
    "SVM": (SVC(class_weight="balanced"), {"kernel": ["linear", "rbf"], "C": [1, 10]}),
}

def evaluate(model, data, prefix):
    start = time.perf_counter()
    pred = model.predict(data["text"])
    seconds = time.perf_counter() - start
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(data["text"])
    else:
        prob = softmax(model.decision_function(data["text"]), axis=1)
    y = data["label"]
    return {f"{prefix}_acc": accuracy_score(y, pred),
            f"{prefix}_precision": precision_score(y, pred, average="macro", zero_division=0),
            f"{prefix}_recall": recall_score(y, pred, average="macro", zero_division=0),
            f"{prefix}_macro_f1": f1_score(y, pred, average="macro"),
            f"{prefix}_weighted_f1": f1_score(y, pred, average="weighted"),
            f"{prefix}_auc": (roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=model.classes_)
                              if y.nunique() == len(model.classes_) else float("nan")),
            f"{prefix}_infer_s": seconds}

def build(tok, vec, red, name, train):
    steps = make_steps(tok, vec, red)
    if red == "chi2":
        n = len(steps[0][1].fit(train["text"]).vocabulary_)
        steps = make_steps(tok, vec, red, n)
    return Pipeline(steps + [("clf", MODELS[name][0])])

def main():
    os.makedirs("results", exist_ok=True)
    train, val, test = load("train"), load("val"), load("test")
    external = load("external_test") if os.path.exists("data/external_test.csv") else None
    done = pd.read_csv(RESULTS, keep_default_na=False).to_dict("records") if os.path.exists(RESULTS) else []
    seen = {(r["tokenizer"], r["vectorizer"], r["reducer"], r["model"]) for r in done}
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

    for tok in TOKENIZERS:
        for vec in VECTORIZERS:
            for red in REDUCERS:
                for name, (_, grid) in MODELS.items():
                    if (tok, vec, red, name) in seen or (name == "NaiveBayes" and red == "svd"):
                        continue
                    search = GridSearchCV(build(tok, vec, red, name, train),
                                          {f"clf__{k}": v for k, v in grid.items()},
                                          scoring="f1_macro", cv=cv, n_jobs=-1)
                    search.fit(train["text"], train["label"])
                    model = search.best_estimator_
                    row = {"tokenizer": tok, "vectorizer": vec, "reducer": red, "model": name,
                           "params": str(search.best_params_), "cv_macro_f1": search.best_score_,
                           "train_s": search.refit_time_,
                           **evaluate(model, val, "val"), **evaluate(model, test, "test")}
                    done.append(row)
                    pd.DataFrame(done).to_csv(RESULTS, index=False)
                    print(f"{tok:8s} {vec:5s} {red:4s} {name:18s} val F1 {row['val_macro_f1']:.3f}")

    res = pd.DataFrame(done)
    best = res.loc[res.groupby("model")["val_macro_f1"].idxmax()].sort_values("val_macro_f1", ascending=False)
    if external is not None:
        rows = []
        for _, r in best.iterrows():
            m = build(r.tokenizer, r.vectorizer, r.reducer, r.model, train)
            m.set_params(**eval(r.params)).fit(train["text"], train["label"])
            pred = m.predict(external["text"])
            rows.append({"model": r.model, "external_acc": accuracy_score(external["label"], pred),
                         "external_macro_f1": f1_score(external["label"], pred, average="macro",
                                                       labels=external["label"].unique())})
        best = best.merge(pd.DataFrame(rows), on="model")
    best.to_csv("results/ml_best.csv", index=False)
    res.groupby(["tokenizer", "model"])["val_macro_f1"].max().unstack().to_csv("results/tokenizer_vs_model.csv")
    res.groupby(["reducer", "model"])["val_macro_f1"].mean().unstack().to_csv("results/reducer_vs_model.csv")

    for _, r in best.iterrows():
        m = build(r.tokenizer, r.vectorizer, r.reducer, r.model, train)
        m.set_params(**eval(r.params)).fit(train["text"], train["label"])
        ConfusionMatrixDisplay.from_estimator(m, test["text"], test["label"], xticks_rotation=45)
        plt.title(f"{r.model} ({r.tokenizer}, {r.vectorizer}, {r.reducer})")
        plt.tight_layout(); plt.savefig(f"figures/cm_{r.model}.png", dpi=200); plt.close()
    print(best[["model", "tokenizer", "vectorizer", "reducer", "val_macro_f1",
                "test_acc", "test_macro_f1"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()
