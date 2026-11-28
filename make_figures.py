"""Figures for the JBCS manuscript. Reads results/ and writes jbcs/fig*.pdf."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("jbcs")
OUT.mkdir(exist_ok=True)
BLUE, GREY = "#1f5fbf", "#9a9a9a"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

# Figure 1: accuracies reported in the dissertation (Table 1 of Schoffen, 2022)
orig = pd.DataFrame({
    "clf": ["KNN", "Random forest", "SVM", "Naive Bayes", "Decision tree (J48)", "Logistic regression", "MLP", "k-means"],
    "Raw samples": [59.18, 55.79, 49.19, 47.23, 54.36, 53.29, 55.97, 50.10],
    "PCA 5": [53.83, 59.71, 49.01, 54.18, 52.40, 55.25, 51.69, 50.05],
    "PCA 30": [57.04, 61.85, 53.29, 50.98, 56.50, 52.94, 53.29, 50.58],
})
conds = ["Raw samples", "PCA 5", "PCA 30"]
orig["best"] = orig[conds].max(axis=1)
orig = orig.sort_values("best")
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for i, (_, r) in enumerate(orig.iterrows()):
    ax.plot([r[conds].min(), r[conds].max()], [i, i], color="#d0d0d0", lw=1.5, zorder=1)
    for c, a in zip(conds, (0.3, 0.6, 1.0)):
        ax.scatter(r[c], i, color=BLUE, alpha=a, s=22, zorder=2, label=c if i == 0 else None)
ax.axvline(50, color=GREY, ls="--", lw=0.8)
ax.set_yticks(range(len(orig)), orig["clf"])
ax.set_xlabel("Accuracy (%), one random 70/30 split")
ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout()
fig.savefig(OUT / "fig1_original.pdf"); fig.savefig(OUT / "fig1_original.png", dpi=110)

# Figure 2: balanced accuracy by protocol, Welch band power without PCA
s = pd.read_csv("results/summary.csv")
w = s[(s.representation == "welch") & (s.pca == "none") & (s.classifier != "Majority baseline")]
p = w.pivot(index="classifier", columns="protocol", values="balanced_accuracy_mean") * 100
p = p.sort_values("loso")
names = {"holdout70_30": "Random 70/30", "window_5fold": "Window 5-fold", "loso": "LOSO"}
style = {"holdout70_30": (GREY, 0.45), "window_5fold": (GREY, 1.0), "loso": (BLUE, 1.0)}
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for i, (clf, r) in enumerate(p.iterrows()):
    ax.plot([r.min(), r.max()], [i, i], color="#d0d0d0", lw=1.5, zorder=1)
    for proto in ["holdout70_30", "window_5fold", "loso"]:
        col, a = style[proto]
        ax.scatter(r[proto], i, color=col, alpha=a, s=22, zorder=2, label=names[proto] if i == 0 else None)
ax.axvline(50, color=GREY, ls="--", lw=0.8)
ax.set_yticks(range(len(p)), p.index)
ax.set_xlabel("Balanced accuracy (%)")
ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout()
fig.savefig(OUT / "fig2_protocols.pdf"); fig.savefig(OUT / "fig2_protocols.png", dpi=110)

# Figure 3: per-participant LOSO balanced accuracy of the best model
f = pd.read_csv("results/per_split.csv")
b = f[(f.protocol == "loso") & (f.representation == "welch") & (f.classifier == "SVM (RBF)") & (f.pca == "pca5")]
vals = b.balanced_accuracy.sort_values().to_numpy() * 100
fig, ax = plt.subplots(figsize=(3.4, 1.9))
ax.bar(range(len(vals)), vals, color=[BLUE if v > 50 else GREY for v in vals], width=0.75)
ax.axhline(50, color="black", lw=0.8, ls="--")
ax.axhline(vals.mean(), color=BLUE, lw=0.8)
ax.text(0, vals.mean() + 1.5, f"mean {vals.mean():.1f}%", color=BLUE, fontsize=6.5)
ax.set_xticks([])
ax.set_xlabel("Held-out participants, sorted")
ax.set_ylabel("Balanced accuracy (%)")
ax.set_ylim(0, 100)
fig.tight_layout()
fig.savefig(OUT / "fig3_per_subject.pdf"); fig.savefig(OUT / "fig3_per_subject.png", dpi=110)
print("figures written")
