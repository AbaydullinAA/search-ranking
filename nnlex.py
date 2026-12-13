import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from fit5 import *


def design(d):
    x = []
    for (
        k
    ) in """pctr pctr_rank z ratio lp_rank item_age_days_rank jacr2 recr2 rarer2 charhitr2 insider2 typicalr2 lengthr2 distance_rank sem idfrec idfprec idfcommon residual semdev idfrecdev idfprecdev precisiondelta prefixprecdelta numcov numprec phrase exact first coverage jac rec prec charhit lp_diff dev pricem price_vs_user_logcat_median_7d distance distance_diff sd psd user_logcat_view_share_7d user_logcat_views_7d_rank aftersame beforesame""".split():
        x.append(d[k].to_numpy())
    for (
        k
    ) in """n ranktop price item_age_days user_item_views_7d user_views_7d user_logcat_views_7d user_item_hours_since_view seen shows paircnt aftershared beforeshared afterrank afterabsrank afternewrank qlen tl count_price count_title""".split():
        x.append(np.log1p(d[k].to_numpy().clip(0)))
    for (
        k
    ) in "inextdp qnextdp iprevdp qprevdp aftercenter beforecenter afterrel aftermax aftermed inextdt qnextdt iprevdt inextspeed qnextspeed".split():
        a = d[k].to_numpy()
        x.append(np.arcsinh(a * (1 if k.endswith(("rel", "speed")) else 500)))
        x.append(np.isfinite(a).astype("f"))
    for k in [27, 10, 20, 19, 101, 97, 29, 30]:
        x.append((d["category"].to_numpy() == k).astype("f"))
    for i in [0, 1, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 20, 24, 25, 26, 27, 28, 29, 30]:
        for suffix in ["", "dev"]:
            x.append(d["lex" + str(i) + suffix].to_numpy())
    for i in [0, 1, 8, 9, 16, 17, 24, 25]:
        x.append(np.log1p(d["lr" + str(i)].to_numpy()))
    for k in [
        "lp",
        "jac",
        "rare",
        "distance",
        "sem",
        "idfprec",
        "item_age_days",
        "user_item_views_7d",
        "aftercenter",
        "inextdp",
        "lex1",
        "lex9",
        "lex17",
        "lex25",
    ]:
        a = np.nan_to_num(d[k].to_numpy())
        if k == "item_age_days":
            a = np.log1p(a.clip(0))
        g = d["gid"].to_numpy()
        start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        size = np.diff(np.r_[start, len(g)])
        diff = a - np.repeat(np.add.reduceat(a, start) / size, size)
        sd = np.repeat(np.sqrt(np.add.reduceat(diff * diff, start) / size), size)
        x.extend([diff / (sd + 0.00001), sd])
    return np.stack(x, axis=1).astype("f")


def net(X, y, size, idcg, Z, seed):
    rng = np.random.default_rng(seed)
    start = np.r_[0, size.cumsum()[:-1]]
    q = (y / idcg).astype("f")
    mu = np.nanmean(X, 0)
    sd = np.nanstd(X, 0) + 0.0001

    def norm(x):
        return np.nan_to_num((x - mu) / sd).clip(-4, 4)

    X = norm(X)
    Z = norm(Z)

    def weight(a, b):
        return (rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f")

    w = [
        weight(X.shape[1], 48),
        np.zeros(48, "f"),
        weight(48, 16),
        np.zeros(16, "f"),
        weight(16, 1),
    ]
    u = [0] * 5
    v = [0] * 5
    t = 0

    def fw(x):
        h = (x @ w[0] + w[1]).clip(0)
        j = (h @ w[2] + w[3]).clip(0)
        return h, j, (j @ w[4]).ravel()

    pred = []
    for epoch in range(13):
        order = rng.permutation(len(size))
        for i in range(0, len(order), 128):
            ids = order[i : i + 128]
            n = size[ids]
            ix = np.r_[0, n.cumsum()[:-1]]
            r = np.repeat(start[ids] - ix, n) + np.arange(n.sum())
            x = X[r] * ((rng.random((1, X.shape[1])) > 0.08).astype("f") / 0.92)
            h, j, s = fw(x)
            e = np.exp(s.clip(-20, 20))
            g = (
                e * np.repeat(np.add.reduceat(q[r], ix) / np.add.reduceat(e, ix), n)
                - q[r]
            )[:, None] / len(n)
            gj = (g @ w[4].T) * (j > 0)
            gh = (gj @ w[2].T) * (h > 0)
            t += 1
            for l, b in enumerate([x.T @ gh, gh.sum(0), h.T @ gj, gj.sum(0), j.T @ g]):
                u[l] = 0.9 * u[l] + 0.1 * b
                v[l] = 0.999 * v[l] + 0.001 * b * b
                w[l] -= (
                    0.0025
                    * np.sqrt(1 - 0.999**t)
                    / (1 - 0.9**t)
                    * u[l]
                    / (np.sqrt(v[l]) + 1e-8)
                )
        if epoch in [6, 8, 10, 12]:
            pred.append(np.concatenate([fw(z)[2] for z in np.array_split(Z, 12)]))
    return np.mean(pred, 0)


def runnet(day):
    d = data("train")
    a = d.filter(c("day") < day)
    del d
    y, size, idcg, _ = info(a)
    X = design(a)
    del a
    b = data("thin").filter(c("day") == day) if day < 5 else data("test")
    Z = design(b)
    scores = []
    for seed in [34, 71, 93, 119]:
        scores.append(net(X, y, size, idcg, Z, seed))
        s = np.mean(scores, axis=0)
        if day < 5:
            report(b, day, s)
        np.save("nnlex" + str(day), s)


if __name__ == "__main__":
    for day in map(int, sys.argv[1]):
        runnet(day)
