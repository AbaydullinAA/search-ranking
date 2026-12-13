import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, polars as pl, re
from collections import Counter

c = pl.col
trans = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            [
                "a",
                "b",
                "v",
                "g",
                "d",
                "e",
                "e",
                "zh",
                "z",
                "i",
                "i",
                "k",
                "l",
                "m",
                "n",
                "o",
                "p",
                "r",
                "s",
                "t",
                "u",
                "f",
                "h",
                "c",
                "ch",
                "sh",
                "sh",
                "",
                "i",
                "",
                "e",
                "yu",
                "ya",
            ],
        )
    )
)


def norm(x):
    return re.findall("[a-zа-яё]+|[0-9]+", (x or "").lower().replace("ё", "е"))


def group(q, titles):
    qw = norm(q)
    words = [norm(t) for t in titles]
    n = len(words)
    for size in [3, 5, 50]:

        def fmt(ws):
            return [
                w[:size] if size != 50 else w.translate(trans)
                for w in ws
                if len(w) > 1 or w.isdigit()
            ]

        query = fmt(qw)
        tok = [fmt(w) for w in words]
        df = Counter(w for t in tok for w in set(t))
        weights = {k: np.log((n + 1) / (df[k] + 0.5)) for k in query}
        qs = set(query)
        rare = max((k for k in query if df[k] > 0), key=weights.get, default=None)
        vals = []
        for t in tok:
            both = qs.intersection(t)
            mass = sum(weights[w] for w in both)
            vals.append(
                [
                    mass,
                    mass / (0.7 + 0.05 * len(t)),
                    sum(1 for w in query if w in both),
                    sum(len(w) for w in both),
                    int(rare in both),
                    min((t.index(w) for w in both), default=30),
                    sum(1 for w in t if w not in qs and df[w] < 3),
                    sum(w in both for w in query[-2:]),
                ]
            )
        yield np.asarray(vals, "f")

    def grams(words):
        s = "".join(words).translate(trans)
        return set(s[i : i + 2] for i in range(len(s) - 1))

    a = grams(qw)
    bs = [grams(t) for t in words]
    df = Counter(w for b in bs for w in b)
    weights = {k: np.log((n + 1) / (df[k] + 0.5)) for k in a}
    vals = []
    for t, b, orig in zip(words, bs, titles):
        h = a & b
        s = orig or ""
        vals.append(
            [
                len(h) / (len(b | a) + 0.01),
                sum(weights[k] for k in sorted(h)),
                sum(w.isupper() for w in s) / (len(s) + 1),
                sum(w.isdigit() for w in s),
                len(s.split()),
                sum(
                    w in s.lower()
                    for w in ["нов", "оригин", "идеал", "состоян", "гарант"]
                ),
                sum(
                    w in s.lower()
                    for w in ["продам", "продаю", "б/у", "срочно", "торг"]
                ),
                len(set(t)),
            ]
        )
    yield np.asarray(vals, "f")


def make(f):
    d = pl.read_parquet(
        f + ".parquet",
        columns=["search_id", "title", "query", "day"]
        + (["target"] if f == "train" else []),
    )
    if f == "train":
        d = d.filter(c("target").max().over("search_id") > 0)
    arr = np.empty((len(d), 32), "f")
    i = 0
    for q, t in (
        d.group_by("search_id", maintain_order=True)
        .agg(c("query").first(), c("title"))
        .select("query", "title")
        .iter_rows()
    ):
        arr[i : i + len(t)] = np.hstack(list(group(q, t)))
        i += len(t)
    keys = ["lex" + str(i) for i in range(32)]
    x = pl.DataFrame(arr, schema=keys).with_columns(
        d["day"], d["search_id"].rle_id().alias("id")
    )
    x = x.with_columns(
        *[(c(z) - c(z).mean().over("id")).alias(z + "dev") for z in keys],
        *[
            c("lex" + str(k)).rank(descending=True).over("id").alias("lr" + str(k))
            for k in [0, 1, 8, 9, 16, 17, 24, 25]
        ]
    )
    for src in ([f, "thin"] if f == "train" else [f]):
        a = x.filter(c("day") >= 3) if src == "thin" else x
        a.drop("id", "day").write_parquet(src + "_lex.parquet")
    print(f)


if __name__ == "__main__":
    for f in ["train", "test"]:
        make(f)
