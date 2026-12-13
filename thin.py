import polars as pl

c = pl.col
d = pl.read_parquet(
    "train.parquet",
    columns=["day", "search_id", "item_id", "query", "pctr", "title", "target"],
).filter(c("day") >= 3)
d = d.with_columns((c("search_id").rle_id() % 3).alias("part"))
x = pl.read_parquet("train_pairs.parquet").filter(c("day") >= 3)
d = d.with_columns(
    pl.len().over("day", "part", "query").alias("freq"),
    pl.len().over("day", "part", "title").alias("tf"),
)
p = c("pctr")
for label, keys in [
    ("item", ["day", "part", "item_id"]),
    ("pair", ["day", "part", "item_id", "query"]),
]:
    d = d.with_columns(
        pl.len().over(keys).alias(label + "cnt"),
        (p - p.mean().over(keys)).alias(label + "delta"),
        (p - p.min().over(keys)).alias(label + "min"),
        (p - p.max().over(keys)).alias(label + "max"),
        (p - p.median().over(keys)).alias(label + "med"),
        pl.len().over(keys + ["pctr"]).alias(label + "exact"),
    )
d = d.filter(c("target").max().over("search_id") > 0)
x = x.with_columns(
    d.select(
        pl.all().exclude(
            "part", "day", "search_id", "item_id", "query", "title", "pctr", "target"
        )
    )
    .cast(pl.Float32)
    .get_columns()
)
x = x.with_columns(
    c("itemcnt").alias("shows"),
    c("itemdelta").alias("pd"),
    *[c(a).min().over("gid").alias(a + "worst") for a in ["itemmax", "pairmax"]],
    (c("pairdelta") / c("pctr")).alias("pairrel"),
    (c("itemdelta") / c("pctr")).alias("itemrel")
)
for a in ["shows", "tf"]:
    x = x.with_columns(
        (c(a) - c(a).mean().over("gid")).alias(a + "diff2"),
        (c(a).rank().over("gid") / c("n")).alias(a + "r2"),
    )
print(x.select((c("shows") > 1).mean()))
x.write_parquet("thin.parquet")
