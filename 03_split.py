import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

DATA = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data/poi_features_AB.parquet"
OUT = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data/splits.parquet"
SEED = 42
BRAND_CAP = 200

df = pl.read_parquet(DATA, columns=["PLACEKEY", "group_id", "naics", "has_brand", "brand_name"]).sort("PLACEKEY")

# keep at most BRAND_CAP random POIs per brand so no single chain dominates train or test
rng = np.random.default_rng(SEED)
n_before = df.height
df = df.with_columns(pl.Series("r", rng.random(df.height)))
df = df.filter(pl.col("r").rank("ordinal").over("group_id") <= BRAND_CAP).drop("r")
print(f"brand cap {BRAND_CAP}: {n_before} -> {df.height} POIs")
y = df["naics"].to_numpy()
groups = df["group_id"].to_numpy()

# test set = one fold of a 5-fold stratified group split (~20%)
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(outer.split(np.zeros(len(y)), y, groups))

# 5 CV folds inside the training set, also grouped by brand
cv_fold = np.full(len(y), -1)
inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (_, val_idx) in enumerate(inner.split(np.zeros(len(train_idx)), y[train_idx], groups[train_idx])):
    cv_fold[train_idx[val_idx]] = k

split = np.where(np.isin(np.arange(len(y)), test_idx), "test", "train")
df = df.with_columns(pl.Series("split", split), pl.Series("cv_fold", cv_fold)).with_columns(
    pl.when(pl.col("split") == "train").then(pl.col("cv_fold")).alias("cv_fold")
)

# checks: no group on both sides, class shares, branded shares, biggest brands
train_groups = set(df.filter(pl.col("split") == "train")["group_id"])
test_groups = set(df.filter(pl.col("split") == "test")["group_id"])
print("groups in both train and test:", len(train_groups & test_groups))
for k in range(5):
    fold_groups = set(df.filter(pl.col("cv_fold") == k)["group_id"])
    other_groups = set(df.filter((pl.col("cv_fold") != k) & (pl.col("split") == "train"))["group_id"])
    assert not fold_groups & other_groups

pl.Config.set_tbl_rows(50)
print(df.group_by("split", "naics").len().with_columns(
    (pl.col("len") / pl.col("len").sum().over("split")).round(3).alias("class_share")).sort("split", "naics"))
print(df.group_by("split").agg(pl.len().alias("pois"), pl.col("has_brand").mean().round(3).alias("branded_share"),
                               pl.col("group_id").n_unique().alias("groups")))
print(df.filter(pl.col("split") == "train").group_by("cv_fold", "naics").len()
      .with_columns((pl.col("len") / pl.col("len").sum().over("cv_fold")).round(3).alias("class_share"))
      .pivot(on="naics", index="cv_fold", values="class_share").sort("cv_fold"))
g = df.group_by("split", "naics", "group_id").len()
print(g.group_by("split", "naics").agg(pl.col("len").sum().alias("pois"),
      (pl.col("len").max() / pl.col("len").sum()).round(3).alias("largest_group_share"),
      (pl.col("len").sort(descending=True).head(5).sum() / pl.col("len").sum()).round(3).alias("top5_share")).sort("split", "naics"))
print(df.group_by("split", "naics").agg(pl.col("has_brand").mean().round(3).alias("branded_share")).sort("split", "naics"))

df.select("PLACEKEY", "group_id", "naics", "split", "cv_fold").write_parquet(OUT)
print("saved", OUT)
