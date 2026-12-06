import json
import sys
import polars as pl

DATA = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/dewey-downloads/7225-2025-full-year/*.parquet"
OUT = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi/audit"

pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_cols(20)
pl.Config.set_fmt_str_lengths(120)

lf = pl.scan_parquet(DATA)
# quick test mode: python 01_audit.py test
if len(sys.argv) > 1 and sys.argv[1] == "test":
    lf = lf.head(2000)

schema = lf.collect_schema()
str_cols = [c for c, t in schema.items() if t == pl.String]
num_cols = [c for c, t in schema.items() if t.is_numeric()]

print("1. Missing rates")
# null, plus empty string / empty JSON for string columns
miss = lf.select(
    [pl.len().alias("n_rows")]
    + [pl.col(c).null_count().alias(c + "|null") for c in schema]
    + [pl.col(c).is_in(["", "{}", "[]"]).sum().alias(c + "|empty") for c in str_cols]
).collect(engine="streaming")
n = miss["n_rows"][0]
rows = []
for c in schema:
    nulls = miss[c + "|null"][0]
    empty = miss[c + "|empty"][0] if c in str_cols else 0
    rows.append({"column": c, "null_pct": round(100 * nulls / n, 2), "empty_pct": round(100 * empty / n, 2)})
miss_df = pl.DataFrame(rows)
print("total rows:", n)
print(miss_df)
miss_df.write_csv(f"{OUT}/missing_rates.csv")

print("\n2. Spend date ranges")
print(
    lf.group_by("SPEND_DATE_RANGE_START", "SPEND_DATE_RANGE_END")
    .agg(pl.len().alias("rows"), pl.col("PLACEKEY").n_unique().alias("pois"))
    .sort("SPEND_DATE_RANGE_START")
    .collect(engine="streaming")
)

# BRANDS is a JSON list like [{"safegraph_brand_id": ..., "safegraph_brand_name": ...}]; "[]" means no brand
base = lf.select(
    "PLACEKEY", "PARENT_PLACEKEY", "TOP_CATEGORY", "SUB_CATEGORY",
    pl.col("NAICS_CODE").cast(pl.Int64).alias("naics"),
    pl.col("BRANDS").str.extract_all(r"SG_BRAND_[0-9a-f]+").alias("brand_ids"),
).with_columns(
    pl.col("brand_ids").list.len().fill_null(0).alias("n_brands"),
    pl.col("brand_ids").list.first().alias("brand_id"),
).collect(engine="streaming")

print("\n3. NAICS code length")
print(base.group_by(pl.col("naics").cast(pl.String).str.len_chars().alias("n_digits")).len())

print("\n4. Subcategory distribution (rows / POIs / brands / unbranded POIs)")
naics = (
    base.group_by("naics")
    .agg(
        pl.col("SUB_CATEGORY").first(),
        pl.len().alias("rows"),
        pl.col("PLACEKEY").n_unique().alias("pois"),
        pl.col("brand_id").drop_nulls().n_unique().alias("brands"),
        pl.col("PLACEKEY").filter(pl.col("n_brands") == 0).n_unique().alias("unbranded_pois"),
    )
    .with_columns((100 * pl.col("unbranded_pois") / pl.col("pois")).round(1).alias("unbranded_pct"))
    .sort("rows", descending=True)
)
print(naics)
naics.write_csv(f"{OUT}/naics_summary.csv")
print("TOP_CATEGORY values:", base["TOP_CATEGORY"].unique().to_list())

print("\n5. Months per POI")
per_poi = base.group_by("PLACEKEY").agg(
    pl.len().alias("months"),
    pl.col("naics").n_unique().alias("n_naics"),
    pl.col("brand_id").n_unique().alias("n_brand_values"),
)
print(per_poi.group_by("months").len().sort("months"))
print("POIs whose NAICS changes across months:", per_poi.filter(pl.col("n_naics") > 1).height)
print("POIs whose brand changes across months:", per_poi.filter(pl.col("n_brand_values") > 1).height)

print("\n6. Brands")
print("rows with PARENT_PLACEKEY:", base["PARENT_PLACEKEY"].is_not_null().sum())
print("rows by number of brands per POI:")
print(base.group_by("n_brands").len().sort("n_brands"))
brand = base.filter(pl.col("n_brands") > 0).group_by("brand_id").agg(
    pl.col("PLACEKEY").n_unique().alias("pois"),
    pl.col("naics").n_unique().alias("n_naics"),
)
print("brands spanning >1 NAICS:", brand.filter(pl.col("n_naics") > 1).height, "of", brand.height)
print("POIs per brand:")
print(brand["pois"].describe())
print("top 15 brands by POIs:")
print(brand.sort("pois", descending=True).head(15))
del base

print("\n7. Numeric columns")
print(lf.select(num_cols).collect(engine="streaming").describe())

print("\n8. JSON structure (3 non-null examples per column, structure only)")
skip = {"BRANDS", "CITY", "CUSTOMER_HOME_CITY", "ISO_COUNTRY_CODE", "LOCATION_NAME", "PARENT_PLACEKEY",
        "PLACEKEY", "POSTAL_CODE", "REGION", "STREET_ADDRESS", "SUB_CATEGORY", "TOP_CATEGORY"}
sample = lf.head(5000).collect()
for c in str_cols:
    if c in skip:
        continue
    vals = sample[c].drop_nulls().head(3).to_list()
    print(f"\n{c}")
    for v in vals:
        try:
            obj = json.loads(v)
        except json.JSONDecodeError:
            print("  not JSON:", v[:80])
            continue
        if isinstance(obj, dict) and list(obj) == ["key_value"]:
            items = obj["key_value"]
            print(f"  key_value list, {len(items)} items, first {[(d['key'], d['value']) for d in items[:5]]}")
        elif isinstance(obj, dict):
            keys = list(obj)
            print(f"  dict, {len(keys)} keys, value type {type(obj[keys[0]]).__name__ if keys else '-'}, first keys {keys[:8]}")
        elif isinstance(obj, list):
            print(f"  list, len {len(obj)}, item type {type(obj[0]).__name__ if obj else '-'}, first items {obj[:5]}")
        else:
            print("  scalar:", obj)

print("\nISO_COUNTRY_CODE value counts")
print(lf.group_by("ISO_COUNTRY_CODE").len().collect(engine="streaming"))
