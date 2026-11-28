"""Re-evaluation of PCA + classical classifiers on the Berkeley Synchronized
Brainwave Dataset (NeuroSky MindWave, single channel), math vs relax.

Usage
-----
    python run_experiments.py --data eeg-data.csv --out results
    python run_experiments.py --synthetic 3000 --out results_smoke   # pipeline check only

`eeg-data.csv` is the file from
https://www.kaggle.com/datasets/berkeley-biosense/synchronized-brainwave-dataset

Every number written to --out comes from this script. Synthetic runs are
labelled SYNTHETIC in every output file and must never be reported.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedKFold,
                                     permutation_test_score, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FS = 512  # MindWave raw sampling rate (Hz)
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
SEED = 42


# --------------------------------------------------------------------------- data
def _ints(s) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", str(s))]


def map_label(label: str) -> str | None:
    """'relax' -> relax; 'math1'..'math12' -> math; everything else dropped."""
    label = str(label).strip()
    if label == "relax":
        return "relax"
    if re.fullmatch(r"math\d+", label):
        return "math"
    return None


def load_kaggle(path: Path, quality_max: int | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["y"] = df["label"].map(map_label)
    df = df[df["y"].notna()].copy()
    if quality_max is not None:
        df = df[df["signal_quality"] <= quality_max]
    df["raw"] = df["raw_values"].map(_ints)
    df["power"] = df["eeg_power"].map(_ints)
    df = df[(df["raw"].map(len) == FS) & (df["power"].map(len) == 8)]
    return df[["id", "y", "raw", "power", "signal_quality", "label"]].rename(columns={"id": "subject"})


def make_synthetic(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Random data in the Kaggle schema. Only for checking that the pipeline runs."""
    subjects = rng.integers(1, 31, n)
    y = np.where(rng.random(n) < 0.7, "math", "relax")
    t = np.arange(FS) / FS
    raw = [list(rng.normal(0, 30, FS) + (8 if c == "relax" else 0) * np.sin(2 * np.pi * 10 * t)) for c in y]
    power = [list(rng.lognormal(10, 1, 8)) for _ in range(n)]
    return pd.DataFrame({"subject": subjects, "y": y, "raw": raw, "power": power,
                         "signal_quality": 0, "label": y})


def band_features(raw: np.ndarray) -> np.ndarray:
    f, pxx = welch(raw, fs=FS, nperseg=256, axis=1)
    absp = np.stack([pxx[:, (f >= lo) & (f < hi)].sum(axis=1) for lo, hi in BANDS.values()], axis=1)
    rel = absp / absp.sum(axis=1, keepdims=True)
    return np.hstack([np.log10(absp + 1e-12), rel])


def representations(df: pd.DataFrame) -> dict[str, np.ndarray]:
    raw = np.vstack(df["raw"].to_numpy())
    return {
        "raw": raw,                                               # 512 time samples (dissertation input)
        "welch": band_features(raw),                              # 5 log powers + 5 relative powers
        "device": np.log1p(np.vstack(df["power"].to_numpy())),    # 8 NeuroSky band powers
    }


# --------------------------------------------------------------------------- models
class KMeansClassifier(BaseEstimator, ClassifierMixin):
    """k-means (k=2) fitted on training data; each cluster takes the majority
    training label. Lets clustering be scored on the same test folds."""

    def __init__(self, random_state: int = SEED):
        self.random_state = random_state

    def fit(self, X, y):
        self.km_ = KMeans(n_clusters=2, n_init=10, random_state=self.random_state).fit(X)
        self.classes_ = np.unique(y)
        y = np.asarray(y)
        self.map_ = {}
        for c in range(2):
            members = y[self.km_.labels_ == c]
            vals, counts = np.unique(members, return_counts=True) if len(members) else (self.classes_, [1])
            self.map_[c] = vals[int(np.argmax(counts))]
        return self

    def predict(self, X):
        return np.array([self.map_[c] for c in self.km_.predict(X)])


def classifiers() -> dict[str, BaseEstimator]:
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=SEED),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), early_stopping=True, max_iter=500, random_state=SEED),
        "k-means (mapped)": KMeansClassifier(),
    }


def pca_options(rep: str) -> dict[str, int | None]:
    return {"none": None, "pca5": 5, "pca30": 30} if rep == "raw" else {"none": None, "pca5": 5}


def pipeline(clf, n_comp):
    steps = [("scale", StandardScaler())]
    if n_comp:
        steps.append(("pca", PCA(n_components=n_comp, random_state=SEED)))
    steps.append(("clf", clone(clf)))
    return Pipeline(steps)


def scores(model, X_te, y_te) -> dict[str, float]:
    pred = model.predict(X_te)
    out = {"accuracy": accuracy_score(y_te, pred),
           "balanced_accuracy": balanced_accuracy_score(y_te, pred),
           "f1_macro": f1_score(y_te, pred, average="macro", zero_division=0),
           "auc": np.nan}
    if len(np.unique(y_te)) == 2:
        pos = (y_te == "math").astype(int)
        try:
            s = model.predict_proba(X_te)[:, list(model.classes_).index("math")]
        except (AttributeError, IndexError):
            try:
                s = model.decision_function(X_te)
                if model.classes_[1] != "math":
                    s = -s
            except AttributeError:
                s = None
        if s is not None:
            out["auc"] = roc_auc_score(pos, s)
    return out


# --------------------------------------------------------------------------- protocols
def splits(protocol: str, y, groups, holdout_reps: int):
    if protocol == "holdout70_30":   # dissertation protocol: random window-level split
        for r in range(holdout_reps):
            idx = np.arange(len(y))
            tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=r)
            yield f"rep{r}", tr, te
    elif protocol == "window_5fold":
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y)):
            yield f"fold{k}", tr, te
    elif protocol == "loso":        # subject-independent
        for tr, te in LeaveOneGroupOut().split(y, y, groups):
            yield f"subject{groups[te][0]}", tr, te


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--quality-max", type=int, default=None,
                    help="keep windows with signal_quality <= this value (NeuroSky: 0 = good contact)")
    ap.add_argument("--holdout-reps", type=int, default=10)
    ap.add_argument("--permutations", type=int, default=200)
    ap.add_argument("--protocols", default="holdout70_30,window_5fold,loso")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(SEED)
    synthetic = args.synthetic > 0
    if synthetic:
        df = make_synthetic(args.synthetic, rng)
    elif args.data:
        df = load_kaggle(args.data, args.quality_max)
    else:
        ap.error("pass --data eeg-data.csv or --synthetic N")
    tag = "SYNTHETIC" if synthetic else "real"
    args.out.mkdir(parents=True, exist_ok=True)

    y = df["y"].to_numpy()
    groups = df["subject"].to_numpy()
    reps = representations(df)

    per_subject = df.groupby(["subject", "y"]).size().unstack(fill_value=0)
    summary = {
        "data": tag, "windows": int(len(df)), "subjects": int(df["subject"].nunique()),
        "class_counts": df["y"].value_counts().to_dict(),
        "majority_share": float(df["y"].value_counts(normalize=True).max()),
        "subjects_missing_a_class": int((per_subject.min(axis=1) == 0).sum()),
        "signal_quality_zero_share": float((df["signal_quality"] == 0).mean()),
        "quality_max_filter": args.quality_max,
    }
    (args.out / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    per_subject.to_csv(args.out / "windows_per_subject.csv")
    print(json.dumps(summary, indent=2))

    # descriptive PCA variance (fit on all windows, after scaling; not used for evaluation)
    var_rows = []
    for rep, X in reps.items():
        p = PCA(random_state=SEED).fit(StandardScaler().fit_transform(X))
        cum = np.cumsum(p.explained_variance_ratio_)
        for k in (5, 30):
            if k <= X.shape[1]:
                var_rows.append({"data": tag, "representation": rep, "components": k, "cumulative_variance": cum[k - 1]})
        var_rows.append({"data": tag, "representation": rep, "components": int(np.searchsorted(cum, 0.95) + 1),
                         "cumulative_variance": 0.95})
    pd.DataFrame(var_rows).to_csv(args.out / "pca_variance.csv", index=False)

    rows = []
    t0 = time.time()
    for protocol in args.protocols.split(","):
        for rep, X in reps.items():
            for pca_name, n_comp in pca_options(rep).items():
                for clf_name, clf in classifiers().items():
                    for split_name, tr, te in splits(protocol, y, groups, args.holdout_reps):
                        model = pipeline(clf, n_comp).fit(X[tr], y[tr])
                        rows.append({"data": tag, "protocol": protocol, "representation": rep, "pca": pca_name,
                                     "classifier": clf_name, "split": split_name, "n_test": len(te),
                                     **scores(model, X[te], y[te])})
                print(f"[{time.time() - t0:7.0f}s] {protocol} {rep} {pca_name}")
    folds = pd.DataFrame(rows)
    folds.to_csv(args.out / "per_split.csv", index=False)

    agg = (folds.groupby(["data", "protocol", "representation", "pca", "classifier"])
           [["accuracy", "balanced_accuracy", "f1_macro", "auc"]].agg(["mean", "std"]).round(4))
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.reset_index().to_csv(args.out / "summary.csv", index=False)

    # PCA vs no PCA under LOSO: Wilcoxon signed-rank across held-out subjects, Holm-corrected
    stats = []
    loso = folds[folds["protocol"] == "loso"]
    for (rep, clf_name), g in loso.groupby(["representation", "classifier"]):
        if clf_name == "Majority baseline":
            continue
        base = g[g["pca"] == "none"].set_index("split")["balanced_accuracy"]
        for pca_name in [p for p in pca_options(rep) if p != "none"]:
            other = g[g["pca"] == pca_name].set_index("split")["balanced_accuracy"].reindex(base.index)
            diff = (other - base).dropna()
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            stats.append({"data": tag, "representation": rep, "classifier": clf_name, "comparison": f"{pca_name} - none",
                          "median_diff": float(diff.median()), "mean_diff": float(diff.mean()),
                          "n_subjects": int(len(diff)), "p": float(p)})
    if stats:
        st = pd.DataFrame(stats)
        st["p_holm"] = holm(st["p"].tolist())
        st.to_csv(args.out / "wilcoxon_pca_vs_none_loso.csv", index=False)

    # permutation test for the best LOSO configuration (by mean balanced accuracy)
    if args.permutations and not loso.empty:
        best = (loso[loso["classifier"] != "Majority baseline"]
                .groupby(["representation", "pca", "classifier"])["balanced_accuracy"].mean().idxmax())
        rep, pca_name, clf_name = best
        model = pipeline(classifiers()[clf_name], pca_options(rep)[pca_name])
        score, _, pval = permutation_test_score(model, reps[rep], y, groups=groups, cv=LeaveOneGroupOut(),
                                                scoring="balanced_accuracy", n_permutations=args.permutations,
                                                random_state=SEED, n_jobs=-1)
        (args.out / "permutation_best_loso.json").write_text(json.dumps(
            {"data": tag, "representation": rep, "pca": pca_name, "classifier": clf_name,
             "balanced_accuracy": score, "p_value": pval, "n_permutations": args.permutations}, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
