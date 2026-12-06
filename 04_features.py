import glob
import sys
import polars as pl

DATA_DIR = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/dewey-downloads/7225-2025-full-year"
CLEAN = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data"
OUT = f"{CLEAN}/model_table.parquet"

# quick test mode: python 04_features.py test  (3000 POIs, nothing written)
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"

TOP_K = 30
MIN_INTER_SHARE = 0.005
# SAME_CATEGORY_BRANDS is excluded: it only lists brands from the POI's own 6-digit NAICS, so it leaks the label
C_FIELDS = {
    "RELATED_CROSS_SHOPPING_PHYSICAL_BRANDS_PCT": "physical",
    "RELATED_CROSS_SHOPPING_LOCAL_BRANDS_PCT": "local",
    "RELATED_CROSS_SHOPPING_ONLINE_MERCHANTS_PCT": "online",
}
KV = pl.Struct({"key_value": pl.List(pl.Struct({"key": pl.String, "value": pl.Float64}))})


def slug(col):
    return col.str.to_lowercase().str.replace_all(r"[^a-z0-9]+", "_").str.strip_chars("_")


splits = pl.read_parquet(f"{CLEAN}/splits.parquet")
if TEST:
    splits = splits.sample(3000, seed=0)
feat = pl.read_parquet(f"{CLEAN}/poi_features_AB.parquet").drop("naics", "group_id")
poi = splits.join(feat, on="PLACEKEY", how="left").with_columns(slug(pl.col("brand_name")).alias("brand_slug"))
keys = poi.select("PLACEKEY", "split", "brand_slug")
files = sorted(glob.glob(f"{DATA_DIR}/*.parquet"))


def load_long(path):
    # one row per (POI-month, field, listed brand); "present" rows mark POI-months where the field exists
    df = pl.scan_parquet(path).select(["PLACEKEY"] + list(C_FIELDS)).collect().join(keys, on="PLACEKEY", how="inner")
    longs, present = [], []
    for c, f in C_FIELDS.items():
        part = df.filter(pl.col(c).is_not_null())
        present.append(part.select("PLACEKEY", pl.lit(f).alias("field")))
        longs.append(
            part.select("PLACEKEY", "split", "brand_slug", pl.col(c).str.json_decode(KV).struct.field("key_value").alias("kv"))
            .explode("kv").drop_nulls("kv").unnest("kv")
            .select("PLACEKEY", "split", "brand_slug", pl.lit(f).alias("field"), slug(pl.col("key")).alias("key"), "value")
        )
    return pl.concat(longs), pl.concat(present)


# pass 1: brand vocabulary per field from training POIs only, excluding each POI's own brand
counts = []
for path in files:
    long, _ = load_long(path)
    counts.append(long.filter((pl.col("split") == "train") & (pl.col("key") != pl.col("brand_slug").fill_null("")))
                  .group_by("field", "key").len())
vocab = (pl.concat(counts).group_by("field", "key").agg(pl.col("len").sum())
         .sort("len", descending=True).group_by("field", maintain_order=True).head(TOP_K))
pl.Config.set_tbl_rows(200)
pl.Config.set_fmt_str_lengths(60)
print("C vocabulary (train POI-months listing each brand):")
print(vocab.sort("field", "len", descending=[False, True]))

# pass 2: wide table of vocab brands per POI-month; listed field without the brand -> 0, missing field -> NaN
months = []
for i, path in enumerate(files):
    long, present = load_long(path)
    long = long.join(vocab.select("field", "key"), on=["field", "key"], how="semi").with_columns(
        pl.concat_str([pl.lit("c_"), pl.col("field"), pl.lit("_"), pl.col("key")]).alias("col"))
    wide = long.pivot(on="col", index="PLACEKEY", values="value", aggregate_function="sum")
    flags = present.with_columns(pl.lit(True).alias("p")).pivot(on="field", index="PLACEKEY", values="p")
    flags = flags.rename({f: f"has_{f}" for f in C_FIELDS.values() if f in flags.columns})
    months.append(flags.join(wide, on="PLACEKEY", how="left").with_columns(pl.lit(i).alias("month")))
monthly = pl.concat(months, how="diagonal")

c_cols = sorted(c for c in monthly.columns if c.startswith("c_"))
fill = []
for f in C_FIELDS.values():
    for c in [c for c in c_cols if c.startswith(f"c_{f}_")]:
        fill.append(pl.when(pl.col(f"has_{f}")).then(pl.col(c).fill_null(0)).alias(c))
monthly = monthly.with_columns(fill)
c_feat = monthly.group_by("PLACEKEY").agg([pl.col(c).median() for c in c_cols])

poi = poi.join(c_feat, on="PLACEKEY", how="left")
# own brand -> NaN
own = []
for c in c_cols:
    brand = c.split("_", 2)[2]
    own.append(pl.when(pl.col("brand_slug") == brand).then(None).otherwise(pl.col(c)).alias(c))
n_own = poi.select([(pl.col("brand_slug") == c.split("_", 2)[2]).sum().alias(c) for c in c_cols]).sum_horizontal()[0]
poi = poi.with_columns(own)
print("own-brand values set to NaN:", n_own)

# merge payment intermediaries seen in < MIN_INTER_SHARE of training POIs into a_inter_other
inter_cols = [c for c in poi.columns if c.startswith("a_inter_")]
train = poi.filter(pl.col("split") == "train")
rare = [c for c in inter_cols if (train[c] > 0).mean() < MIN_INTER_SHARE]
poi = poi.with_columns(pl.sum_horizontal(rare).alias("a_inter_other")).drop(rare)
print("kept intermediaries:", [c for c in inter_cols if c not in rare], "merged:", len(rare))

id_cols = ["PLACEKEY", "group_id", "naics", "split", "cv_fold", "has_brand", "brand_name", "n_months"]
a_cols = sorted(c for c in poi.columns if c.startswith("a_"))
b_cols = sorted(c for c in poi.columns if c.startswith("b_"))
poi = poi.select(id_cols + a_cols + b_cols + c_cols)
print(f"POIs: {poi.height}, A: {len(a_cols)}, B: {len(b_cols)}, C: {len(c_cols)}")
nulls = poi.select(c_cols).null_count().transpose(include_header=True, column_names=["nulls"])
print("C null % (min / median / max):", [round(100 * nulls["nulls"].quantile(q) / poi.height, 2) for q in [0, 0.5, 1]])
print(poi.select(c_cols[:5] + c_cols[-5:]).describe())

if not TEST:
    poi.write_parquet(OUT)
    print("saved", OUT)
