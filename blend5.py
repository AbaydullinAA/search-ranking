from ctxfit import *


def result(day):
    src = "thin" if day < 5 else "test"
    v = pl.read_parquet(src + "_ctx.parquet", columns=["ctx8dev", "ctx0"])
    if day < 5:
        d = pl.read_parquet("thin_sem.parquet", columns=["gid", "day", "target"])
        v = v.filter(d["day"] == day)
    a = blend(day)[1]
    b = np.load("nnlex" + str(day) + ".npy")
    h = np.load("ctx" + str(day) + ".npy")
    t = v["ctx8dev"].fill_null(0).to_numpy().clip(-1, 1)
    s = 0.75 * a + 0.25 * b / b.std() + 0.4 * (h - a) + 0.25 * t
    assert np.isfinite(s).all()
    if day == 5:
        return s
    d = d.filter(c("day") == day)
    _, size, _, metric = info(d)
    old, new = metric(a), metric(s)
    mask = v["ctx0"].is_not_null().to_numpy()[np.r_[0, size.cumsum()[:-1]]]
    print(
        day,
        len(size),
        old.mean(),
        new.mean(),
        (new - old).mean(),
        "no context",
        (~mask).sum(),
        (new - old)[~mask].mean(),
        "context",
        mask.sum(),
        (new - old)[mask].mean(),
    )
    return old, new


if __name__ == "__main__":
    a, b = np.hstack([result(i) for i in [3, 4]])
    diff = b - a
    print(a.mean(), b.mean(), diff.mean(), diff.std() / np.sqrt(len(diff)))
    rng = np.random.default_rng(42)
    print(
        np.quantile(
            np.concatenate(
                [rng.choice(diff, (100, len(diff))).mean(1) for i in range(50)]
            ),
            [0.025, 0.975],
        )
    )
