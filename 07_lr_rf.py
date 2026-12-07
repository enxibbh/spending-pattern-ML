import json
import os
import sys
import time
import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TABLE = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data/model_table.parquet"
RESULTS = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi/results"

# usage: python 07_lr_rf.py lr|rf [test]   (test: 20k POIs, small models, nothing written)
MODEL = sys.argv[1]
TEST = len(sys.argv) > 2 and sys.argv[2] == "test"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
assert MODEL in ("lr", "rf")

# right-skewed amount/count features, log-transformed for LR only (stateless, no fitting)
LOG_COLS = ["a_monthly_spend", "a_monthly_transactions", "a_monthly_customers", "a_spend_per_transaction",
            "a_spend_per_customer", "a_median_spend_per_transaction", "a_median_spend_per_customer",
            "a_p25_spend_per_transaction", "a_p75_spend_per_transaction", "a_transactions_per_customer",
            "a_daily_spend_cv"]

if MODEL == "lr":
    GRID = [{"C": c} for c in [0.01, 0.1, 1, 10]]
else:
    GRID = [{"min_samples_leaf": m} for m in [1, 5, 20]]
if TEST:
    GRID = GRID[:2]


def make_model(params):
    if MODEL == "lr":
        # imputer medians, missing indicators and scaling are learned inside the pipeline on the training fold only
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=params["C"], class_weight="balanced", max_iter=2000))
    # sklearn random forest handles NaN natively, same as XGBoost
    return RandomForestClassifier(n_estimators=20 if TEST else 300, max_features="sqrt",
                                  min_samples_leaf=params["min_samples_leaf"], class_weight="balanced_subsample",
                                  n_jobs=N_JOBS, random_state=42)


df = pl.read_parquet(TABLE)
if TEST:
    df = df.sample(20000, seed=0)
labels = sorted(df["naics"].unique().to_list())
y = df["naics"].replace_strict({l: i for i, l in enumerate(labels)}).to_numpy()
is_train = (df["split"] == "train").to_numpy()
fold = df["cv_fold"].fill_null(-1).to_numpy()
has_brand = df["has_brand"].to_numpy()

a_cols = [c for c in df.columns if c.startswith("a_")]
b_cols = [c for c in df.columns if c.startswith("b_")]
c_cols = [c for c in df.columns if c.startswith("c_")]
FEATURE_SETS = {"A": a_cols, "AB": a_cols + b_cols, "ABC": a_cols + b_cols + c_cols}

# leakage checks: features, split and folds
id_cols = {"PLACEKEY", "group_id", "naics", "split", "cv_fold", "has_brand", "brand_name", "n_months"}
assert not id_cols & set(FEATURE_SETS["ABC"])
assert not [c for c in FEATURE_SETS["ABC"] if "samecat" in c]
groups = df["group_id"].to_numpy()
assert not set(groups[is_train]) & set(groups[~is_train]), "group in both train and test"
assert (fold[~is_train] == -1).all() and (fold[is_train] >= 0).all()
for k in range(5):
    assert not set(groups[fold == k]) & set(groups[is_train & (fold != k)]), f"group shared across CV fold {k}"
print("leakage checks passed")


def evaluate(y_true, y_pred, brand_mask):
    report = classification_report(y_true, y_pred, labels=range(len(labels)), target_names=[str(l) for l in labels],
                                   output_dict=True, zero_division=0)
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": report["accuracy"],
        "per_class": {str(l): report[str(l)] for l in labels},
        "macro_f1_branded": f1_score(y_true[brand_mask], y_pred[brand_mask], average="macro"),
        "macro_f1_unbranded": f1_score(y_true[~brand_mask], y_pred[~brand_mask], average="macro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(labels))).tolist(),
    }


y_tr, y_te = y[is_train], y[~is_train]
fold_tr = fold[is_train]
brand_te = has_brand[~is_train]
results = {"model": MODEL, "labels": labels}
cv_rows = []
oof = df.filter(pl.Series(is_train)).select("PLACEKEY", "naics", "cv_fold", "has_brand", "brand_name")
predictions = df.filter(~pl.Series(is_train)).select("PLACEKEY", "naics", "has_brand", "brand_name")

for name, cols in FEATURE_SETS.items():
    X = df.select(cols).to_numpy().astype(np.float32)
    if MODEL == "lr":
        idx = [cols.index(c) for c in LOG_COLS]
        assert np.nanmin(X[:, idx]) >= 0
        X[:, idx] = np.log1p(X[:, idx])
    X_tr, X_te = X[is_train], X[~is_train]

    # grouped 5-fold CV; keep out-of-fold probabilities for every config
    oof_proba = {}
    for i, params in enumerate(GRID):
        t0 = time.time()
        proba = np.zeros((len(y_tr), len(labels)))
        scores = []
        for k in range(5):
            tr, va = fold_tr != k, fold_tr == k
            model = make_model(params).fit(X_tr[tr], y_tr[tr])
            proba[va] = model.predict_proba(X_tr[va])
            scores.append(f1_score(y_tr[va], proba[va].argmax(axis=1), average="macro"))
        oof_proba[i] = proba
        cv_rows.append({"feature_set": name, **params, "cv_macro_f1": np.mean(scores), "cv_std": np.std(scores),
                        **{f"fold{k}": s for k, s in enumerate(scores)}})
        print(f"{MODEL} {name} {params}: CV macro F1 {np.mean(scores):.4f} ± {np.std(scores):.4f}, {time.time() - t0:.0f}s",
              flush=True)

    # pick the best config on CV only, refit on the full training set, predict test once
    rows = [r for r in cv_rows if r["feature_set"] == name]
    best_i = int(np.argmax([r["cv_macro_f1"] for r in rows]))
    params = GRID[best_i]
    model = make_model(params).fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)
    pred = proba.argmax(axis=1)
    results[f"{MODEL}_{name}"] = {"params": params, "n_features": len(cols), "cv_macro_f1": rows[best_i]["cv_macro_f1"],
                                  "cv_std": rows[best_i]["cv_std"], **evaluate(y_te, pred, brand_te)}
    print(f"{MODEL} {name} best {params}: test macro F1 = {results[f'{MODEL}_{name}']['macro_f1']:.4f}", flush=True)

    oof = oof.with_columns(*[pl.Series(f"oof_{name}_{l}", oof_proba[best_i][:, i]) for i, l in enumerate(labels)])
    predictions = predictions.with_columns(
        pl.Series(f"pred_{name}", np.array(labels)[pred]),
        *[pl.Series(f"proba_{name}_{l}", proba[:, i]) for i, l in enumerate(labels)],
    )

print(pl.DataFrame(cv_rows).select("feature_set", *GRID[0].keys(), "cv_macro_f1", "cv_std"))
print("\nTest summary")
for name in FEATURE_SETS:
    r = results[f"{MODEL}_{name}"]
    print(f"{MODEL}_{name:4s} macro F1 {r['macro_f1']:.4f}  branded {r['macro_f1_branded']:.4f}  "
          f"unbranded {r['macro_f1_unbranded']:.4f}  per-class F1 {[round(r['per_class'][str(l)]['f1-score'], 3) for l in labels]}")

if not TEST:
    os.makedirs(RESULTS, exist_ok=True)
    pl.DataFrame(cv_rows).write_csv(f"{RESULTS}/{MODEL}_cv_results.csv")
    with open(f"{RESULTS}/{MODEL}_test_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    oof.write_parquet(f"{RESULTS}/{MODEL}_oof_predictions.parquet")
    predictions.write_parquet(f"{RESULTS}/{MODEL}_test_predictions.parquet")
    print("saved results to", RESULTS)
