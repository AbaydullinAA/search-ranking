import polars as pl, numpy as np, re
from collections import Counter

c = pl.col
g = "gid"


def norm(s):
    return re.sub("[^0-9a-zа-я]", " ", (s or "").lower().replace("ё", "е")).split()


def grams(w):
    return {w[i : i + 3] for i in range(len(w) - 2)}


def textfeatures(q, ts):
    words = norm(q)
    qw = set(words)
    compact = "".join(words)
    qg = grams(compact)
    titles = [norm(t) for t in ts]
    df = Counter(w for t in titles for w in set(t))
    n = len(ts)
    for t in titles:
        s = "".join(t)
        tg = grams(s)
        common = len(qg & tg)
        shared = qw.intersection(t)
        yield [
            common / (len(qg) + 0.1),
            common / (len(tg) + 0.1),
            common / (len(qg | tg) + 0.1),
            sum(len(w) for w in shared) / (len(compact) + 0.1),
            sum(n / (df[w] + 1) for w in shared),
            sum(df[w] for w in set(t) - qw) / (n * (len(t) + 0.1)),
            sum(w in s for w in qw),
            s.find(compact),
            int(s == compact),
            int(bool(words and words[0] in t)),
            int(bool(words and words[-1] in t)),
            len(s),
            len(compact),
            sum(w.isdigit() and w not in qw for w in t),
        ]


names = "rec prec jac charhit rare typical inside pos exact head tail length qlen othernum".split()
for f in ["train", "test"]:
    x = pl.read_parquet(f + "_extra.parquet")
    d = pl.read_parquet(
        f + ".parquet",
        columns=["search_id", "day", "query", "title", "item_id", "pctr"]
        + (["target"] if f == "train" else []),
    )
    d = d.with_columns(
        pl.len().over("day", "item_id").alias("shows"),
        (c("pctr") - c("pctr").mean().over("day", "item_id")).alias("pd"),
        pl.len().over("day", "query").alias("freq"),
        pl.len().over("day", "title").alias("tf"),
    )
    if f == "train":
        d = d.filter(c("target").max().over("search_id") > 0)
    d = d.rechunk()
    arr = np.empty((len(x), len(names)), dtype="f")
    i = 0
    for q, ts in (
        d.group_by("search_id", maintain_order=True)
        .agg(c("query").first(), c("title"))
        .select("query", "title")
        .iter_rows()
    ):
        arr[i : i + len(ts)] = list(textfeatures(q, ts))
        i += len(ts)
    assert i == len(x)
    x = x.hstack(pl.DataFrame(arr, schema=names)).hstack(
        d.select("shows", "pd", "freq", "tf").cast(pl.Float32)
    )
    x = x.with_columns(
        (c("pctr_diff") / (c("sd") + 0.00001)).alias("z"),
        (c("pctr").rank(descending=True).over(g)).alias("ranktop"),
        c("lp").std().over(g).alias("psd"),
        (c("item_age_days") + 1).log().alias("age"),
        (c("lp") - c("lp").median().over(g)).alias("pricem"),
        (c("price") % 100).alias("roundness"),
        (c("price_vs_user_logcat_median_7d").fill_null(0).abs()).alias("ud"),
    )
    for a in [
        "jac",
        "rec",
        "rare",
        "typical",
        "charhit",
        "inside",
        "length",
        "shows",
        "tf",
        "age",
        "dev",
        "ud",
        "othernum",
    ]:
        x = x.with_columns(
            (c(a) - c(a).mean().over(g)).alias(a + "diff2"),
            (c(a).rank().over(g) / c("n")).alias(a + "r2"),
        )
    x = x.drop(
        "lrank",
        "count_location_id",
        "locp",
        "share",
        "localdiff",
        "count_location_iddelta",
    )
    x.write_parquet(f + "_rich.parquet")
    print(f, x.shape)
