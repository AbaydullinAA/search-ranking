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
        "user_views_7d",
    ]
    d = pl.read_parquet(
        f + ".parquet", columns=cols + (["target"] if f == "train" else [])
    )
    if thin:
        d = d.filter(c("day") >= 3)
    d = d.with_row_index("idx").with_columns(c("search_id").rle_id().alias("id"))
    if f == "train":
        d = d.with_columns(c("target").max().over("id").alias("keep"))
    else:
        d = d.with_columns(pl.lit(1).alias("keep"))
    d = d.with_columns((c("id") % (3 if thin else 1)).alias("part"))
    ix = d.filter(c("keep") > 0).select("idx")
    keys = ["day", "item_id", "part"]
    d = d.filter(pl.len().over(keys) > 1).sort(["item_age_days", "idx"])
    for side, shift in [("after", -1), ("before", 1)]:
        k = ["id", "other"]
        a = d.select(
            "idx",
            "id",
            "pctr",
            c("id").shift(shift).over(keys).alias("other"),
            (c("pctr").shift(shift).over(keys) - c("pctr")).alias("change"),
            (c("user_views_7d").shift(shift).over(keys) == c("user_views_7d")).alias(
                "same"
            ),
        ).drop_nulls("other")
        b = c("change")
        a = a.select(
            "idx",
            *[
                z.alias(side + n)
                for n, z in [
                    ("shared", pl.len().over(k)),
                    ("same", c("same")),
                    ("center", b - b.median().over(k)),
                    ("rank", b.rank(descending=True).over(k)),
                    ("med", b.median().over(k)),
                    ("rel", b / (b.abs().median().over(k) + 0.0001)),
                    ("absrank", b.abs().rank(descending=True).over(k)),
                    ("spread", b.std().over(k)),
                    ("newrank", (c("pctr") + b).rank(descending=True).over(k)),
                    ("max", b.max().over(k) - b),
                ]
            ]
        )
        ix = ix.join(a, on="idx", how="left", maintain_order="left")
    del d, a
    src = "thin" if thin else f
    x = pl.read_parquet(src + "_time.parquet")
    x = x.drop(
        [
            z
            for z in x.columns
            if "cross" in z
            or z.endswith(("nextdays", "prevdays", "match", "nextprice", "prevprice"))
        ]
    )
    x = x.hstack(ix.drop("idx").cast(pl.Float32))
    x = x.with_columns(
        *[
            c(z).max().over("gid").alias(z + "best")
            for z in ["aftercenter", "aftershared", "afterrel", "beforecenter"]
        ],
        (c("aftercenter") / c("pctr")).alias("jump")
    )
    x.write_parquet(src + "_over.parquet")
    print(src, x.shape)


if __name__ == "__main__":
    make("train")
    make("train", True)
    make("test")
