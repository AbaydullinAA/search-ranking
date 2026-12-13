import polars as pl

c = pl.col
for f in ["train", "test"]:
    x = pl.read_parquet(f + "_rich.parquet")
    d = pl.read_parquet(
        f + ".parquet",
        columns=["day", "search_id", "item_id", "query", "pctr"]
        + (["target"] if f == "train" else []),
    )
    p = c("pctr")
    for label, keys in [
        ("item", ["day", "item_id"]),
        ("pair", ["day", "item_id", "query"]),
    ]:
        d = d.with_columns(
            pl.len().over(keys).alias(label + "cnt"),
            (p - p.mean().over(keys)).alias(label + "delta"),
            (p - p.min().over(keys)).alias(label + "min"),
            (p - p.max().over(keys)).alias(label + "max"),
            (p - p.median().over(keys)).alias(label + "med"),
            pl.len().over(keys + ["pctr"]).alias(label + "exact"),
        )
    if f == "train":
        d = d.filter(c("target").max().over("search_id") > 0)
    x = x.hstack(
        d.select(
            pl.all().exclude("day", "search_id", "item_id", "query", "pctr", "target")
        ).cast(pl.Float32)
    )
    x = x.with_columns(
        *[c(a).min().over("gid").alias(a + "worst") for a in ["itemmax", "pairmax"]],
        (c("pairdelta") / c("pctr")).alias("pairrel"),
        (c("itemdelta") / c("pctr")).alias("itemrel")
    )
    x.write_parquet(f + "_pairs.parquet")
    print(f, len(x))
