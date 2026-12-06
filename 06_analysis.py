import json
import os
import sys
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

TABLE = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data/model_table.parquet"
ENXI = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi"
RESULTS = f"{ENXI}/results"
FIGURES = f"{ENXI}/figures"

# quick test mode: python 06_analysis.py test  (small sample, few trees, nothing written)
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
REPEATS = 2 if TEST else 5

df = pl.read_parquet(TABLE)
metrics = json.load(open(f"{RESULTS}/xgb_test_metrics.json"))
labels = metrics["labels"]
if TEST:
    df = df.sample(20000, seed=0)
y = df["naics"].replace_strict({l: i for i, l in enumerate(labels)}).to_numpy()
is_train = (df["split"] == "train").to_numpy()
fold = df["cv_fold"].fill_null(-1).to_numpy()

a_cols = [c for c in df.columns if c.startswith("a_")]
b_cols = [c for c in df.columns if c.startswith("b_")]
c_cols = [c for c in df.columns if c.startswith("c_")]
FEATURE_SETS = {"A": a_cols, "AB": a_cols + b_cols, "ABC": a_cols + b_cols + c_cols}
pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(12)
pl.Config.set_fmt_str_lengths(40)

# 1. per-fold CV scores with each set's best params, for a paired comparison
BASE = dict(objective="multi:softprob", learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", eval_metric="mlogloss", random_state=42, n_jobs=N_JOBS)
fold_rows = []
y_tr, fold_tr = y[is_train], fold[is_train]
for name, cols in FEATURE_SETS.items():
    X_tr = df.filter(pl.Series(is_train)).select(cols).to_numpy().astype(np.float32)
    params = metrics[f"xgb_{name}"]["params"]
    for k in range(5):
        tr, va = fold_tr != k, fold_tr == k
        model = XGBClassifier(**BASE, **params, n_estimators=30 if TEST else 1000, early_stopping_rounds=5 if TEST else 50)
        model.fit(X_tr[tr], y_tr[tr], sample_weight=compute_sample_weight("balanced", y_tr[tr]),
                  eval_set=[(X_tr[va], y_tr[va])],
                  sample_weight_eval_set=[compute_sample_weight("balanced", y_tr[va])], verbose=False)
        fold_rows.append({"feature_set": name, "fold": k, "macro_f1": f1_score(y_tr[va], model.predict(X_tr[va]), average="macro")})
    print(name, "fold scores done", flush=True)

folds = pl.DataFrame(fold_rows).pivot(on="feature_set", index="fold", values="macro_f1").with_columns(
    (pl.col("AB") - pl.col("A")).alias("AB_minus_A"),
    (pl.col("ABC") - pl.col("AB")).alias("ABC_minus_AB"),
    (pl.col("ABC") - pl.col("A")).alias("ABC_minus_A"),
)
print("\n1. Per-fold CV macro F1 (same folds for all sets)")
print(folds)
for d in ["AB_minus_A", "ABC_minus_AB", "ABC_minus_A"]:
    print(f"{d}: mean {folds[d].mean():+.4f}, std {folds[d].std():.4f}, positive in {(folds[d] > 0).sum()}/5 folds")

# 2. permutation importance of the final ABC model on the test set
model = XGBClassifier()
model.load_model(f"{ENXI}/models/xgb_ABC.ubj")
cols = FEATURE_SETS["ABC"]
X_te = df.filter(~pl.Series(is_train)).select(cols).to_numpy().astype(np.float32)
y_te = y[~is_train]
base_f1 = f1_score(y_te, model.predict(X_te), average="macro")
rng = np.random.default_rng(42)


def perm_drop(idx):
    # shuffle the given columns together (same row permutation) and measure the macro F1 drop
    drops = []
    for _ in range(REPEATS):
        Xp = X_te.copy()
        Xp[:, idx] = X_te[rng.permutation(len(X_te))][:, idx]
        drops.append(base_f1 - f1_score(y_te, model.predict(Xp), average="macro"))
    return np.mean(drops), np.std(drops)


blocks = {
    "A: ticket size": ["a_spend_per_transaction", "a_median_spend_per_transaction", "a_p25_spend_per_transaction",
                       "a_p75_spend_per_transaction", "a_spend_per_customer", "a_median_spend_per_customer"],
    "A: volume": ["a_monthly_spend", "a_monthly_transactions", "a_monthly_customers"],
    "A: visit frequency": [c for c in a_cols if c.startswith("a_freq_")] + ["a_transactions_per_customer"],
    "A: weekday pattern": [c for c in a_cols if c.startswith("a_dow_")],
    "A: daily pattern": ["a_active_day_share", "a_daily_spend_cv"],
    "A: online share": ["a_online_spend_share", "a_online_tx_share"],
    "A: customer income": [c for c in a_cols if c.startswith("a_income_")],
    "A: payment intermediary": [c for c in a_cols if c.startswith("a_inter_")],
}
assert sorted(sum(blocks.values(), [])) == sorted(a_cols)
for service in ["bnpl", "delivery", "payment", "rideshare", "streaming", "wireless"]:
    blocks[f"B: {service}"] = [c for c in b_cols if c.startswith(f"b_{service}_")]
for field in ["physical", "local", "online"]:
    blocks[f"C: {field} cross-shopping"] = [c for c in c_cols if c.startswith(f"c_{field}_")]
blocks = {"Group A (all)": a_cols, "Group B (all)": b_cols, "Group C (all)": c_cols, **blocks}

rows = []
for name, bcols in blocks.items():
    m, s = perm_drop([cols.index(c) for c in bcols])
    rows.append({"block": name, "n_features": len(bcols), "f1_drop": m, "std": s})
block_imp = pl.DataFrame(rows)
print(f"\n2a. Permutation importance by block (ABC model, test macro F1 {base_f1:.4f})")
print(block_imp)

rows = []
for i, c in enumerate(cols):
    m, s = perm_drop([i])
    rows.append({"feature": c, "f1_drop": m, "std": s})
feat_imp = pl.DataFrame(rows).sort("f1_drop", descending=True)
print("\n2b. Top 20 single features")
print(feat_imp.head(20))

# 3. error analysis on the test predictions of the ABC model
pred = pl.read_parquet(f"{RESULTS}/xgb_test_predictions.parquet").select("PLACEKEY", "pred_ABC")
top_feats = feat_imp["feature"].head(10).to_list()
te = df.filter(~pl.Series(is_train)).join(pred, on="PLACEKEY", how="inner").with_columns(
    (pl.col("pred_ABC") == pl.col("naics")).alias("correct"))


def macro_f1(g):
    return f1_score(g["naics"].to_numpy(), g["pred_ABC"].to_numpy(), average="macro", labels=labels)


print("\n3a. Largest brands in test (accuracy of ABC model)")
brands = (te.filter(pl.col("has_brand")).group_by("brand_name", "naics")
          .agg(pl.len().alias("n"), pl.col("correct").mean().round(3).alias("accuracy"),
               pl.col("pred_ABC").mode().first().alias("most_common_pred")))
print(brands.sort("n", descending=True).head(15))
print("Worst brands with n >= 30")
print(brands.filter(pl.col("n") >= 30).sort("accuracy").head(15))

print("\n3b. By number of months of data")
te = te.with_columns(pl.col("n_months").cut([1, 3, 6, 9], labels=["1", "2-3", "4-6", "7-9", "10-12"]).alias("months_bin"),
                     pl.col("a_monthly_spend").qcut(5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]).alias("spend_bin"))
by_months = te.group_by("months_bin").agg(pl.len().alias("n"), pl.col("correct").mean().round(3).alias("accuracy"))
by_months = by_months.with_columns(pl.Series("macro_f1", [round(macro_f1(te.filter(pl.col("months_bin") == b)), 3)
                                                          for b in by_months["months_bin"]])).sort("months_bin")
print(by_months)

print("\n3c. By monthly spend quintile")
by_spend = te.group_by("spend_bin").agg(pl.len().alias("n"), pl.col("correct").mean().round(3).alias("accuracy"))
by_spend = by_spend.with_columns(pl.Series("macro_f1", [round(macro_f1(te.filter(pl.col("spend_bin") == b)), 3)
                                                        for b in by_spend["spend_bin"]])).sort("spend_bin")
print(by_spend)

print("\n3d. Median of top-10 features by true -> predicted class")
profile = (te.with_columns(pl.format("{} -> {}", "naics", "pred_ABC").alias("true_to_pred"))
           .group_by("true_to_pred").agg(pl.len().alias("n"), *[pl.col(c).median().round(3) for c in top_feats])
           .sort("true_to_pred"))
print(profile.transpose(include_header=True, header_name="feature", column_names="true_to_pred"))

# 4. figures
if not TEST:
    os.makedirs(FIGURES, exist_ok=True)
    blue = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    names = {722511: "Full-service\n722511", 722513: "Limited-service\n722513", 722515: "Snack & beverage\n722515"}
    cm = np.array(metrics["xgb_ABC"]["confusion_matrix"])
    cm_row = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm_row, cmap=blue, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm_row[i, j]:.0%}\n({cm[i, j]:,})", ha="center", va="center", fontsize=9,
                    color="white" if cm_row[i, j] > 0.5 else "#1a1a1a")
    ax.set_xticks(range(3), [names[l] for l in labels], fontsize=9)
    ax.set_yticks(range(3), [names[l] for l in labels], fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"XGBoost (A+B+C) on test set, row-normalized\nmacro F1 = {metrics['xgb_ABC']['macro_f1']:.3f}", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/confusion_matrix_xgb_ABC.png", dpi=200)

    plot = block_imp.filter(~pl.col("block").str.contains("all")).sort("f1_drop")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(plot["block"], plot["f1_drop"], xerr=plot["std"], height=0.6, color="#2370cd",
            error_kw={"ecolor": "#555555", "elinewidth": 1})
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.set_xlabel("Drop in test macro F1 when the block is shuffled")
    ax.set_title("Permutation importance by feature block (XGBoost A+B+C)", fontsize=10)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{FIGURES}/permutation_importance_blocks.png", dpi=200)

    folds.write_csv(f"{RESULTS}/xgb_cv_fold_scores.csv")
    block_imp.write_csv(f"{RESULTS}/perm_importance_blocks.csv")
    feat_imp.write_csv(f"{RESULTS}/perm_importance_features.csv")
    brands.write_csv(f"{RESULTS}/error_by_brand.csv")
    by_months.write_csv(f"{RESULTS}/error_by_months.csv")
    by_spend.write_csv(f"{RESULTS}/error_by_spend.csv")
    profile.write_csv(f"{RESULTS}/error_feature_profile.csv")
    print("saved tables to", RESULTS, "and figures to", FIGURES)
