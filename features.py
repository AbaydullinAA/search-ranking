import polars as pl
from pathlib import Path

c = pl.col
g = "gid"


def words(x):
    return (
        c(x)
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all("ё", "е")
        .str.extract_all(r"[a-zа-я]+|\d+")
    )


def prepare(f):
    path = Path(f + ".parquet")
    if not path.exists():
        pl.read_csv(f + ".csv.gz", infer_schema_length=10000).write_parquet(path)
    d = pl.read_parquet(path).with_columns(c("search_id").rle_id().alias(g))
    if f == "train":
        d = d.filter(c("target").max().over(g) > 0)
    print(d.shape)
    d = d.with_columns(
        words("query").alias("q"),
        words("title").alias("t"),
        c("price").clip(0).log1p().alias("lp"),
        c("price_vs_user_logcat_median_7d").abs().alias("distance"),
    )
    d = d.with_columns(
        c("q").list.len().alias("ql"),
        c("t").list.len().alias("tl"),
        c("q").list.set_intersection("t").list.len().alias("hits"),
        c("title").str.len_chars().alias("chars"),
        (c("t").list.first() == c("q").list.first()).alias("first"),
        c("title")
        .str.to_lowercase()
        .str.contains(c("query").str.to_lowercase(), literal=True)
        .alias("phrase"),
    )
    d = d.with_columns(
        (c("hits") / (1 + c("tl"))).alias("precision"),
        (c("hits") / (0.001 + c("ql"))).alias("coverage"),
    )
    d = (
        d.drop("q", "t", "query", "search_id")
        .with_columns(
            pl.len().over(g).alias("n"),
            *[
                pl.len().over(g, x).alias("count_" + x)
                for x in [
                    "location_id",
                    "title",
                    "price",
                    "user_logcat_hours_since_view",
                ]
            ],
            c("user_item_views_7d").sum().over(g).alias("seen"),
            c("pctr").mean().over(g, "location_id").alias("locp")
        )
        .drop("title", "item_id")
    )
    for x in [
        "pctr",
        "lp",
        "item_age_days",
        "user_logcat_views_7d",
        "distance",
        "hits",
        "user_logcat_hours_since_view",
    ]:
        a = c(x)
        d = d.with_columns(
            (a.rank("average").over(g) / c("n")).alias(x + "_rank"),
            (a - a.mean().over(g)).alias(x + "_diff"),
        )
    a = c("pctr")
    d = d.with_columns(
        (a.max().over(g) - a).alias("gap"),
        a.std().over(g).alias("sd"),
        (a / a.mean().over(g)).alias("ratio"),
        (c("lp") - c("lp").median().over(g)).abs().alias("dev"),
        (c("count_location_id") / c("n")).alias("share"),
        (a - c("locp")).alias("localdiff"),
    )
    d.select(pl.all().cast(pl.Float32)).write_parquet(f + "_features.parquet")


if __name__ == "__main__":
    for f in ["train", "test"]:
        prepare(f)
