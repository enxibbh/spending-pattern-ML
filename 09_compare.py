import json
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENXI = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi"
RESULTS = f"{ENXI}/results"
MODELS = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost"}
COLORS = {"lr": "#0072B2", "rf": "#E69F00", "xgb": "#009E73"}  # Okabe-Ito, colorblind-safe
SETS = ["A", "AB", "ABC"]

metrics = {m: json.load(open(f"{RESULTS}/{m}_test_metrics.json")) for m in MODELS}
labels = [str(l) for l in metrics["xgb"]["labels"]]

rows = []
for strategy in ["most_frequent", "stratified"]:
    r = metrics["xgb"][f"dummy_{strategy}"]
    rows.append({"model": f"dummy_{strategy}", "feature_set": "-", "cv_macro_f1": None, "cv_std": None,
                 "test_macro_f1": r["macro_f1"], "test_accuracy": r["accuracy"],
                 **{f"f1_{l}": r["per_class"][l]["f1-score"] for l in labels},
                 "branded": r["macro_f1_branded"], "unbranded": r["macro_f1_unbranded"]})
for m in MODELS:
    for s in SETS:
        r = metrics[m][f"{m}_{s}"]
        rows.append({"model": m, "feature_set": s, "cv_macro_f1": r["cv_macro_f1"], "cv_std": r["cv_std"],
                     "test_macro_f1": r["macro_f1"], "test_accuracy": r["accuracy"],
                     **{f"f1_{l}": r["per_class"][l]["f1-score"] for l in labels},
                     "branded": r["macro_f1_branded"], "unbranded": r["macro_f1_unbranded"]})
table = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4))
pl.Config.set_tbl_rows(20)
pl.Config.set_tbl_cols(12)
print(table)

# paired comparison on the same CV folds (each model with its own best params)
xgb_folds = pl.read_csv(f"{RESULTS}/xgb_cv_fold_scores.csv")
folds = {("xgb", s): xgb_folds.sort("fold")[s].to_numpy() for s in SETS}
for m in ["lr", "rf"]:
    cv = pl.read_csv(f"{RESULTS}/{m}_cv_results.csv")
    for s in SETS:
        best = cv.filter(pl.col("feature_set") == s).sort("cv_macro_f1", descending=True).row(0, named=True)
        folds[(m, s)] = np.array([best[f"fold{k}"] for k in range(5)])
print("\nPaired CV differences (5 folds)")
for s in SETS:
    for a, b in [("xgb", "rf"), ("xgb", "lr"), ("rf", "lr")]:
        d = folds[(a, s)] - folds[(b, s)]
        print(f"{s:4s} {a} - {b}: mean {d.mean():+.4f}, std {d.std():.4f}, positive in {(d > 0).sum()}/5 folds")
for m in MODELS:
    d = folds[(m, "ABC")] - folds[(m, "A")]
    print(f"{m} ABC - A: mean {d.mean():+.4f}, positive in {(d > 0).sum()}/5 folds")

table.write_csv(f"{RESULTS}/model_comparison.csv")

# figure: CV (mean ± std) and test macro F1 by feature set, one line per model
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
x = np.arange(len(SETS))
for ax, kind in zip(axes, ["cv", "test"]):
    for i, m in enumerate(MODELS):
        sub = table.filter(pl.col("model") == m)
        yv = sub["cv_macro_f1" if kind == "cv" else "test_macro_f1"].to_numpy()
        err = sub["cv_std"].to_numpy() if kind == "cv" else None
        ax.errorbar(x + (i - 1) * 0.06, yv, yerr=err, color=COLORS[m], marker="o", markersize=7, linewidth=2,
                    capsize=3, label=MODELS[m])
        ax.annotate(f"{yv[-1]:.3f}", (x[-1] + (i - 1) * 0.06, yv[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#333333")
    ax.set_xticks(x, ["A\nown spending", "A+B\n+ service use", "A+B+C\n+ cross-shopping"], fontsize=9)
    ax.set_xlim(-0.3, 2.5)
    ax.set_title("5-fold grouped CV (mean ± std)" if kind == "cv" else "Held-out test set", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Macro F1")
axes[0].set_ylim(0.54, 0.64)
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
dummy = metrics["xgb"]
fig.suptitle("Macro F1 by model and feature set", fontsize=11)
fig.text(0.5, -0.02, f"Baselines (test): majority class {dummy['dummy_most_frequent']['macro_f1']:.3f}, "
         f"stratified random {dummy['dummy_stratified']['macro_f1']:.3f}. Y-axis does not start at 0.",
         ha="center", fontsize=8, color="#555555")
fig.tight_layout()
fig.savefig(f"{ENXI}/figures/model_comparison.png", dpi=200, bbox_inches="tight")
print("saved", f"{RESULTS}/model_comparison.csv", "and figures/model_comparison.png")
