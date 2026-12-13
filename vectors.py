import os

for k in ["OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "2"
import polars as pl, numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

c = pl.col


def vectors():
    v = CountVectorizer(
        token_pattern=r"[а-яёa-z]+|\d+",
        min_df=6,
        max_features=90000,
        binary=True,
        dtype=np.float32,
    )
    titles = (
        pl.read_parquet("train.parquet", columns=["day", "title"])
        .filter(c("day") < 3)["title"]
        .drop_nulls()
        .unique(maintain_order=True)
    )
    m = v.fit_transform(titles.to_list())
    freq = np.asarray(m.sum(axis=0)).ravel()
    idf = np.log(len(titles) / (1 + freq))
    ctx = (m.T @ m).tocsr()
    ctx.setdiag(0)
    ctx.eliminate_zeros()
    ctx.data = np.maximum(
        0,
        np.log(
            ctx.data
            * len(titles)
            / (freq[ctx.indices] * np.repeat(freq, np.diff(ctx.indptr)))
        ),
    ) * np.sqrt(ctx.data)
    ctx.eliminate_zeros()
    rng = np.random.default_rng(42)
    vec = normalize(ctx @ rng.normal(size=(len(freq), 128)).astype("f"))
    vec = vec * idf[:, None]
    print("vectors", vec.shape)
    return v, idf, vec


def encode(v, idf, vec, q, t):
    q = v.transform(q)
    t = v.transform(t)
    a = normalize(q @ vec)
    b = normalize(t @ vec)
    common = q.multiply(t)

    def mass(m):
        return np.asarray(m @ idf).ravel()

    inter = mass(common)
    return np.column_stack(
        [
            (a * b).sum(1),
            inter / (mass(q) + 0.01),
            inter / (mass(t) + 0.01),
            inter,
            (normalize((q - common) @ vec) * normalize((t - common) @ vec)).sum(1),
        ]
    )


def build(f, v, idf, vec):
    d = pl.read_parquet(
        f + ".parquet",
        columns=["search_id", "query", "title", "day"]
        + (["target"] if f == "train" else []),
    )
    if f == "train":
        d = d.filter(c("target").max().over("search_id") > 0)
    vals = np.vstack(
        [
            encode(
                v,
                idf,
                vec,
                z["query"].fill_null("").to_list(),
                z["title"].fill_null("").to_list(),
            )
            for z in d.iter_slices(25000)
        ]
    )
    names = ["sem", "idfrec", "idfprec", "idfcommon", "residual"]
    a = pl.DataFrame(vals, schema=names).with_columns(d["search_id"], d["day"])
    a = a.with_columns(
        *[(c(z) - c(z).mean().over("search_id")).alias(z + "dev") for z in names],
        *[c(z).rank().over("search_id").alias(z + "rank") for z in names]
    )
    for src in ([f, "thin"] if f == "train" else [f]):
        x = pl.read_parquet(src + "_over.parquet")
        b = a.filter(c("day") >= 3) if src == "thin" else a
        x.hstack(b.drop("day", "search_id")).write_parquet(src + "_sem.parquet")
        del x
    print(f)


if __name__ == "__main__":
    model = vectors()
    for f in ["train", "test"]:
        build(f, *model)
