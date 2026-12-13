import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import polars as pl, numpy as np, re
from collections import defaultdict, Counter

c = pl.col


def tokens(s):
    return set(k[:4] for k in re.findall("[a-zа-яё]+|[0-9]+", (s or "").lower()))


def prepare(f, thin=False):
    cols = "day search_id location_id category query title user_views_7d user_logcat_views_7d user_logcat_median_view_price_7d user_logcat_hours_since_view price".split()
    d = pl.read_parquet(
        f + ".parquet", columns=cols + (["target"] if f == "train" else [])
    )
    if thin:
        d = d.filter(c("day") >= 3)
    d = d.with_columns(c("search_id").rle_id().alias("id"))
    if f == "train":
        d = d.with_columns(c("target").max().over("id").alias("keep"))
    else:
        d = d.with_columns(pl.lit(1).alias("keep"))
    d = d.with_columns((c("id") % (3 if thin else 1)).alias("part"))
    k = "day part location_id category user_views_7d user_logcat_views_7d user_logcat_median_view_price_7d".split()
    summary = d.group_by("id", maintain_order=True).agg(
        *[c(z).first() for z in k],
        c("query").first(),
        c("user_logcat_hours_since_view").min(),
        c("price").median(),
        c("keep").first(),
        pl.len()
    )
    groups = defaultdict(list)
    offset = 0
    for row in summary.iter_rows():
        i, *key, q, time, p, keep, n = row
        if time is not None and key[-2] and key[-3]:
            groups[tuple(key)].append(
                (
                    time,
                    i,
                    tokens(q),
                    np.log1p(max(p or 0, 0)),
                    offset if keep else -1,
                    n,
                )
            )
        if keep:
            offset += n
    r = d.filter(c("keep") > 0)
    titles = r["title"].to_list()
    prices = r["price"].fill_null(0).clip(0).log1p().to_numpy()
    del d, r
    out = np.full((offset, 18), np.nan, dtype="f")
    for rows in groups.values():
        if len(rows) < 2 or len(rows) > 120:
            continue
        rows.sort()
        for time, i, q, p, lo, n in rows:
            if lo < 0:
                continue
            other = [
                (t - time, w, z)
                for t, j, w, z, _, _ in rows
                if i != j and w != q and abs(t - time) < 12
            ]
            if not other:
                continue
            a = Counter(w for t, words, z in other for w in words - q)
            b = Counter(w for t, words, z in other for w in words)
            nxt = next((x for x in other if x[0] > 0), None)
            prev = next((x for x in other[::-1] if x[0] < 0), None)
            med = np.median([z for t, words, z in other])
            for j in range(lo, lo + n):
                title = tokens(titles[j])
                row = [
                    len(other),
                    len(rows),
                    sum(a[w] for w in title),
                    sum(b[w] for w in title) / len(other),
                    len(title & a.keys()),
                    abs(prices[j] - med),
                ]
                for x in [nxt, prev]:
                    if x is None:
                        row.extend([np.nan] * 6)
                    else:
                        delta, w, z = x
                        row.extend(
                            [
                                abs(delta),
                                len(title & w),
                                len(title & (w - q)),
                                len(title & (q - w)),
                                len(title & w) / (len(title | w) + 0.1),
                                abs(prices[j] - z),
                            ]
                        )
                out[j] = row
    src = "thin" if thin else f
    names = ["ctx" + str(i) for i in range(18)]
    print(src, np.isfinite(out[:, 0]).mean())
    x = pl.DataFrame(out, schema=names).fill_nan(None)
    gid = pl.read_parquet(src + "_sem.parquet", columns=["gid"])["gid"]
    x = x.with_columns(gid)
    x = x.with_columns(
        *[
            (c(z) - c(z).mean().over("gid")).alias(z + "dev")
            for z in names
            if z not in ["ctx0", "ctx1", "ctx6", "ctx12"]
        ]
    )
    x.drop("gid").write_parquet(src + "_ctx.parquet")


if __name__ == "__main__":
    prepare("train")
    prepare("train", True)
    prepare("test")
