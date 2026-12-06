import json
import os
import sys
import time
import numpy as np
import polars as pl
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

TABLE = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data/model_table.parquet"
ENXI = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi"
RESULTS = f"{ENXI}/results"
MODELS = f"{ENXI}/models"

# quick test mode: python 05_xgboost.py test  (20k POIs, 2 configs, few trees, nothing written)
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))

GRID = [{"max_depth": d, "min_child_weight": m} for d in [4, 6, 8] for m in [1, 10]]
BASE = dict(objective="multi:softprob", learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", eval_metric="mlogloss", random_state=42, n_jobs=N_JOBS)
MAX_TREES, EARLY_STOP = 1000, 50
if TEST:
    GRID, MAX_TREES, EARLY_STOP = GRID[:2], 30, 5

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
results = {"labels": labels, "n_train": int(is_train.sum()), "n_test": int((~is_train).sum())}
predictions = df.filter(~pl.Series(is_train)).select("PLACEKEY", "naics", "has_brand", "brand_name")

for strategy in ["most_frequent", "stratified"]:
    dummy = DummyClassifier(strategy=strategy, random_state=42).fit(np.zeros((len(y_tr), 1)), y_tr)
    results[f"dummy_{strategy}"] = evaluate(y_te, dummy.predict(np.zeros((len(y_te), 1))), brand_te)
    print(f"dummy {strategy}: test macro F1 = {results[f'dummy_{strategy}']['macro_f1']:.4f}")

cv_rows = []
for name, cols in FEATURE_SETS.items():
    X = df.select(cols).to_numpy().astype(np.float32)
    X_tr, X_te = X[is_train], X[~is_train]

    # grouped 5-fold CV over the grid; early stopping on the validation fold picks the number of trees
    for params in GRID:
        scores, iters = [], []
        t0 = time.time()
        for k in range(5):
            tr, va = fold_tr != k, fold_tr == k
            model = XGBClassifier(**BASE, **params, n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOP)
            model.fit(X_tr[tr], y_tr[tr], sample_weight=compute_sample_weight("balanced", y_tr[tr]),
                      eval_set=[(X_tr[va], y_tr[va])],
                      sample_weight_eval_set=[compute_sample_weight("balanced", y_tr[va])], verbose=False)
            scores.append(f1_score(y_tr[va], model.predict(X_tr[va]), average="macro"))
            iters.append(model.best_iteration + 1)
        cv_rows.append({"feature_set": name, **params, "cv_macro_f1": np.mean(scores), "cv_std": np.std(scores),
                        "mean_trees": np.mean(iters)})
        print(f"{name} {params}: CV macro F1 {np.mean(scores):.4f} ± {np.std(scores):.4f}, "
              f"trees {np.mean(iters):.0f}, {time.time() - t0:.0f}s", flush=True)

    # refit best config on the full training set, evaluate once on test
    best = max([r for r in cv_rows if r["feature_set"] == name], key=lambda r: r["cv_macro_f1"])
    params = {"max_depth": best["max_depth"], "min_child_weight": best["min_child_weight"]}
    n_trees = int(round(best["mean_trees"]))
    model = XGBClassifier(**BASE, **params, n_estimators=n_trees)
    model.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr), verbose=False)
    proba = model.predict_proba(X_te)
    pred = proba.argmax(axis=1)

    results[f"xgb_{name}"] = {"params": params, "n_trees": n_trees, "n_features": len(cols),
                              "cv_macro_f1": best["cv_macro_f1"], "cv_std": best["cv_std"],
                              **evaluate(y_te, pred, brand_te)}
    print(f"{name} best {params}, {n_trees} trees: test macro F1 = {results[f'xgb_{name}']['macro_f1']:.4f}", flush=True)
    predictions = predictions.with_columns(
        pl.Series(f"pred_{name}", np.array(labels)[pred]),
        *[pl.Series(f"proba_{name}_{l}", proba[:, i]) for i, l in enumerate(labels)],
    )
    if not TEST:
        os.makedirs(MODELS, exist_ok=True)
        model.save_model(f"{MODELS}/xgb_{name}.ubj")

print(pl.DataFrame(cv_rows))
print("\nTest summary")
for key in ["dummy_most_frequent", "dummy_stratified", "xgb_A", "xgb_AB", "xgb_ABC"]:
    r = results[key]
    print(f"{key:20s} macro F1 {r['macro_f1']:.4f}  branded {r['macro_f1_branded']:.4f}  unbranded {r['macro_f1_unbranded']:.4f}  "
          f"per-class F1 {[round(r['per_class'][str(l)]['f1-score'], 3) for l in labels]}")

if not TEST:
    os.makedirs(RESULTS, exist_ok=True)
    pl.DataFrame(cv_rows).write_csv(f"{RESULTS}/xgb_cv_results.csv")
    with open(f"{RESULTS}/xgb_test_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    predictions.write_parquet(f"{RESULTS}/xgb_test_predictions.parquet")
    print("saved results to", RESULTS)
