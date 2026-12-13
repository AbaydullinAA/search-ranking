import polars as pl

c = pl.col


def make(f, thin=False):
    cols = [
        "day",
        "search_id",
        "item_id",
        "query",
        "pctr",
        "item_age_days",
        "price",
        "title",
    ]
    d = pl.read_parquet(
        f + ".parquet", columns=cols + (["target"] if f == "train" else [])
    )
    if thin:
        d = d.filter(c("day") >= 3)
    d = d.with_row_index("idx").with_columns(
        (c("search_id").rle_id() % (3 if thin else 1)).alias("part")
    )
    if f == "train":
        d = d.with_columns(c("target").max().over("search_id").alias("keep"))
    else:
        d = d.with_columns(pl.lit(1).alias("keep"))
    base = pl.read_parquet("thin.parquet" if thin else f + "_pairs.parquet")
    ix = d.filter(c("keep") > 0).select("idx")
    keys = ["item_id", "part"]
    d = d.filter(pl.len().over(keys) > 1).sort(["day", "item_age_days", "idx"])
    features = []
    for prefix, k in [("i", keys), ("q", keys + ["query"])]:
        for side, shift in [("next", -1), ("prev", 1)]:
            tag = prefix + side
            p = c("pctr")
            gap = c("item_age_days").shift(shift).over(k) - c("item_age_days")
            diff = p.shift(shift).over(k) - p
            same = c("day").shift(shift).over(k) == c("day")
            features.extend(
                [
                    pl.when(same).then(diff).alias(tag + "dp"),
                    pl.when(same).then(gap.abs()).alias(tag + "dt"),
                    pl.when(~same).then(diff).alias(tag + "cross"),
                    pl.when(~same).then(gap.abs()).alias(tag + "days"),
                ]
            )
            if prefix == "i":
                features.extend(
                    [
                        (c("query").shift(shift).over(k) == c("query")).alias(
                            tag + "match"
                        ),
                        (c("price").shift(shift).over(k) == c("price")).alias(
                            tag + "price"
                        ),
                    ]
                )
    d = d.select("idx", *features)
    a = (
        ix.join(d, on="idx", how="left", maintain_order="left")
        .drop("idx")
        .cast(pl.Float32)
    )
    for tag in ["inext", "qnext", "iprev", "qprev"]:
        a = a.with_columns(
            (c(tag + "dp") / (c(tag + "dt") + 0.0005)).alias(tag + "speed")
        )
    x = base.hstack(a)
    x = x.with_columns(
        *[
            (c(z) / c("pctr")).alias(z + "rel")
            for z in ["inextdp", "qnextdp", "inextcross", "qnextcross"]
        ],
        *[
            c(z).max().over("gid").alias(z + "max")
            for z in ["inextdp", "qnextdp", "inextspeed", "qnextspeed"]
        ]
    )
    x.write_parquet(("thin_time" if thin else f + "_time") + ".parquet")
    print(f, thin, x.shape)


if __name__ == "__main__":
    make("train")
    make("train", True)
    make("test")
