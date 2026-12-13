from features import c, g, pl, words

for f in ["train", "test"]:
    d = pl.read_parquet(
        f + ".parquet",
        columns=["search_id", "query", "title"] + (["target"] if f == "train" else []),
    )
    if f == "train":
        d = d.filter(c("target").max().over("search_id") > 0)
    d = d.select(words("query").alias("q"), words("title").alias("t"))
    x = pl.read_parquet(f + "_features.parquet")
    for k, expr in [
        ("prefix", pl.element().str.slice(0, 4)),
        ("num", pl.element().filter(pl.element().str.contains(r"^\d"))),
    ]:
        a, b = [c(i).list.eval(expr) for i in ["q", "t"]]
        h = a.list.set_intersection(b).list.len()
        x = x.hstack(
            d.select(
                h.alias(k),
                (h / (a.list.len() + 0.01)).alias(k + "cov"),
                (h / (b.list.len() + 0.1)).alias(k + "prec"),
            )
        )
    x = x.with_columns(
        *[
            (c(z) - c(z).mean().over(g)).alias(z + "delta")
            for z in [
                "prefix",
                "num",
                "precision",
                "prefixprec",
                "count_location_id",
                "tl",
            ]
        ],
        (c("pctr").rank().over(g, "location_id") / c("count_location_id")).alias(
            "lrank"
        ),
        (c("prefix") - c("hits").cast(pl.Float32)).alias("partial")
    )
    x.write_parquet(f + "_extra.parquet")
