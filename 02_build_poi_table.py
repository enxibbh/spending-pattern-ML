import glob
import sys
import polars as pl

DATA_DIR = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/dewey-downloads/7225-2025-full-year"
OUT = "/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data/poi_features_AB.parquet"

# quick test mode: python 02_build_poi_table.py test  (3000 rows per month, nothing written)
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FREQ = {"1": "1", "2": "2", "3": "3", "4": "4", "5-10": "5_10", ">10": "gt10"}
INCOME = {"<25k": "lt25k", "25-45k": "25_45k", "45-60k": "45_60k", "60-75k": "60_75k",
          "75-100k": "75_100k", "100-150k": "100_150k", ">150k": "gt150k"}
B_FIELDS = {
    "RELATED_BUYNOWPAYLATER_SERVICE_PCT": "bnpl",
    "RELATED_DELIVERY_SERVICE_PCT": "delivery",
    "RELATED_PAYMENT_PLATFORM_PCT": "payment",
    "RELATED_RIDESHARE_SERVICE_PCT": "rideshare",
    "RELATED_STREAMING_CABLE_PCT": "streaming",
    "RELATED_WIRELESS_CARRIER_PCT": "wireless",
}
COLS = ["PLACEKEY", "NAICS_CODE", "BRANDS", "RAW_TOTAL_SPEND", "RAW_NUM_TRANSACTIONS", "RAW_NUM_CUSTOMERS",
        "MEDIAN_SPEND_PER_TRANSACTION", "MEDIAN_SPEND_PER_CUSTOMER", "SPEND_PER_TRANSACTION_PERCENTILES",
        "ONLINE_SPEND", "ONLINE_TRANSACTIONS", "SPEND_BY_DAY_OF_WEEK", "DAY_COUNTS", "SPEND_BY_DAY",
        "BUCKETED_CUSTOMER_FREQUENCY", "BUCKETED_CUSTOMER_INCOMES", "SPEND_BY_TRANSACTION_INTERMEDIARY"] + list(B_FIELDS)

KV = pl.Struct({"key_value": pl.List(pl.Struct({"key": pl.String, "value": pl.Float64}))})
BRAND = pl.List(pl.Struct({"safegraph_brand_id": pl.String, "safegraph_brand_name": pl.String}))


def kv_wide(df, col, prefix):
    # {"key_value": [{"key": k, "value": v}, ...]} -> one column per key
    long = (
        df.select("row", pl.col(col).str.json_decode(KV).struct.field("key_value").alias("kv"))
        .explode("kv")
        .drop_nulls("kv")
        .unnest("kv")
        .with_columns(pl.concat_str([pl.lit(prefix),
                                     pl.col("key").str.to_lowercase().str.replace_all(r"[^a-z0-9]+", "_").str.strip_chars("_")]).alias("key"))
    )
    return long.pivot(on="key", index="row", values="value", aggregate_function="sum")


def load_month(path):
    lf = pl.scan_parquet(path).select(COLS)
    if TEST:
        lf = lf.head(3000)
    df = lf.collect().with_row_index("row")

    d = df.with_columns(
        pl.col("BRANDS").str.json_decode(BRAND).list.first().alias("brand"),
        pl.col("SPEND_PER_TRANSACTION_PERCENTILES").str.json_decode(pl.Struct({"25": pl.Float64, "75": pl.Float64})),
        pl.col("SPEND_BY_DAY_OF_WEEK").str.json_decode(pl.Struct({x: pl.Float64 for x in DAYS})),
        pl.col("DAY_COUNTS").str.json_decode(pl.Struct({x: pl.Float64 for x in DAYS})),
        pl.col("SPEND_BY_DAY").str.json_decode(pl.List(pl.Float64)),
        pl.col("BUCKETED_CUSTOMER_FREQUENCY").str.json_decode(pl.Struct({k: pl.Float64 for k in FREQ})),
        pl.col("BUCKETED_CUSTOMER_INCOMES").str.json_decode(pl.Struct({k: pl.Float64 for k in INCOME})),
    )
    month = d.select(
        "row", "PLACEKEY",
        pl.col("NAICS_CODE").cast(pl.Int64).alias("naics"),
        pl.col("brand").struct.field("safegraph_brand_id").alias("brand_id"),
        pl.col("brand").struct.field("safegraph_brand_name").alias("brand_name"),
        pl.col("RAW_TOTAL_SPEND").alias("spend"),
        pl.col("RAW_NUM_TRANSACTIONS").cast(pl.Float64).alias("tx"),
        pl.col("RAW_NUM_CUSTOMERS").cast(pl.Float64).alias("cust"),
        pl.col("ONLINE_SPEND").alias("online_spend"),
        pl.col("ONLINE_TRANSACTIONS").cast(pl.Float64).alias("online_tx"),
        pl.col("MEDIAN_SPEND_PER_TRANSACTION").alias("med_spt"),
        pl.col("MEDIAN_SPEND_PER_CUSTOMER").alias("med_spc"),
        pl.col("SPEND_PER_TRANSACTION_PERCENTILES").struct.field("25").alias("p25_spt"),
        pl.col("SPEND_PER_TRANSACTION_PERCENTILES").struct.field("75").alias("p75_spt"),
        *[pl.col("SPEND_BY_DAY_OF_WEEK").struct.field(x).alias(f"dowspend_{x[:3].lower()}") for x in DAYS],
        *[pl.col("DAY_COUNTS").struct.field(x).alias(f"dowcount_{x[:3].lower()}") for x in DAYS],
        (pl.col("SPEND_BY_DAY").list.eval(pl.element() > 0).list.sum() / pl.col("SPEND_BY_DAY").list.len()).alias("active_day_share"),
        (pl.col("SPEND_BY_DAY").list.std() / pl.col("SPEND_BY_DAY").list.mean()).alias("daily_spend_cv"),
        *[pl.col("BUCKETED_CUSTOMER_FREQUENCY").struct.field(k).alias(f"freq_{v}") for k, v in FREQ.items()],
        *[pl.col("BUCKETED_CUSTOMER_INCOMES").struct.field(k).alias(f"income_{v}") for k, v in INCOME.items()],
        *[pl.col(c).is_not_null().alias(f"has_{p}") for c, p in B_FIELDS.items()],
    )
    month = month.join(kv_wide(df, "SPEND_BY_TRANSACTION_INTERMEDIARY", "inter_"), on="row", how="left")
    for c, p in B_FIELDS.items():
        month = month.join(kv_wide(df, c, f"b_{p}_"), on="row", how="left")
    return month.drop("row")


files = sorted(glob.glob(f"{DATA_DIR}/*.parquet"))
monthly = pl.concat([load_month(f) for f in files], how="diagonal")
print("POI-month rows:", monthly.height)

# B fields: key absent from a present list -> 0, whole field missing -> NaN
b_fill = []
for p in B_FIELDS.values():
    for c in [c for c in monthly.columns if c.startswith(f"b_{p}_")]:
        b_fill.append(pl.when(pl.col(f"has_{p}")).then(pl.col(c).fill_null(0)).alias(c))
monthly = monthly.with_columns(b_fill)

inter_cols = [c for c in monthly.columns if c.startswith("inter_")]
b_cols = sorted(c for c in monthly.columns if c.startswith("b_"))
dow = [x[:3].lower() for x in DAYS]

poi = monthly.group_by("PLACEKEY").agg(
    pl.col("naics").n_unique().alias("n_naics"),
    pl.col("naics").first(),
    pl.col("brand_id").drop_nulls().mode().sort().first(),
    pl.len().alias("n_months"),
    pl.col("spend").median().alias("a_monthly_spend"),
    pl.col("tx").median().alias("a_monthly_transactions"),
    pl.col("cust").median().alias("a_monthly_customers"),
    (pl.col("spend").sum() / pl.col("tx").sum()).alias("a_spend_per_transaction"),
    (pl.col("tx") / pl.col("cust")).median().alias("a_transactions_per_customer"),
    (pl.col("spend") / pl.col("cust")).median().alias("a_spend_per_customer"),
    pl.col("med_spt").median().alias("a_median_spend_per_transaction"),
    pl.col("med_spc").median().alias("a_median_spend_per_customer"),
    pl.col("p25_spt").median().alias("a_p25_spend_per_transaction"),
    pl.col("p75_spt").median().alias("a_p75_spend_per_transaction"),
    (pl.col("online_spend").sum() / pl.col("spend").sum()).alias("a_online_spend_share"),
    (pl.col("online_tx").sum() / pl.col("tx").sum()).alias("a_online_tx_share"),
    pl.col("active_day_share").median().alias("a_active_day_share"),
    pl.col("daily_spend_cv").median().alias("a_daily_spend_cv"),
    # average spend per calendar weekday, normalized below
    *[(pl.col(f"dowspend_{x}").sum() / pl.col(f"dowcount_{x}").sum()).alias(f"dow_{x}") for x in dow],
    *[pl.col(f"freq_{v}").sum() for v in FREQ.values()],
    *[pl.col(f"income_{v}").sum() for v in INCOME.values()],
    *[pl.col(c).sum() for c in inter_cols],
    *[pl.col(c).median() for c in b_cols],
)


def shares(cols, prefix):
    # bucket totals -> shares; NaN when the POI has no data for this group
    total = pl.sum_horizontal(cols)
    return [pl.when(total > 0).then(pl.col(c) / total).alias(prefix + c) for c in cols]


freq_cols = [f"freq_{v}" for v in FREQ.values()]
income_cols = [f"income_{v}" for v in INCOME.values()]
dow_cols = [f"dow_{x}" for x in dow]
poi = poi.with_columns(
    shares(dow_cols, "a_") + shares(freq_cols, "a_") + shares(income_cols, "a_") + shares(inter_cols, "a_")
).drop(dow_cols + freq_cols + income_cols + inter_cols)

# labels and groups
n_all = poi.height
n_buffet = poi.filter(pl.col("naics") == 722514).height
n_changed = poi.filter(pl.col("n_naics") > 1).height
poi = poi.filter((pl.col("n_naics") == 1) & (pl.col("naics") != 722514)).drop("n_naics")

brand_names = monthly.filter(pl.col("brand_id").is_not_null()).group_by("brand_id").agg(pl.col("brand_name").mode().sort().first())
poi = poi.join(brand_names, on="brand_id", how="left").with_columns(
    pl.col("brand_id").is_not_null().alias("has_brand"),
    pl.coalesce(pl.col("brand_id"), pl.concat_str([pl.lit("POI_"), pl.col("PLACEKEY")])).alias("group_id"),
)

id_cols = ["PLACEKEY", "naics", "brand_id", "brand_name", "has_brand", "group_id", "n_months"]
a_cols = sorted(c for c in poi.columns if c.startswith("a_"))
b_cols = sorted(c for c in poi.columns if c.startswith("b_"))
poi = poi.select(id_cols + a_cols + b_cols)

print(f"POIs: {n_all}, dropped 722514: {n_buffet}, dropped NAICS-changing: {n_changed}, kept: {poi.height}")
print(poi.group_by("naics").agg(pl.len().alias("pois"), pl.col("has_brand").mean().round(3).alias("branded_share"),
                                pl.col("brand_id").n_unique().alias("brands")).sort("naics"))
print(f"A features: {len(a_cols)}, B features: {len(b_cols)}")
print("B columns:", b_cols)
pl.Config.set_tbl_rows(100)
print(poi.select(a_cols + b_cols).null_count().transpose(include_header=True, column_names=["nulls"])
      .with_columns((100 * pl.col("nulls") / poi.height).round(2).alias("null_pct")))
print(poi.select(a_cols).describe())

if not TEST:
    poi.write_parquet(OUT)
    print("saved", OUT)
