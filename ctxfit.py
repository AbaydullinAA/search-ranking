from blend4 import *


def data(src):
    a = pl.read_parquet(src + "_sem.parquet")
    x = pl.read_parquet(src + "_ctx.parquet")
    return a.hstack(x)


def fit(day):
    d = data("train")
    a = d.filter((c("day") < day) & c("ctx0").is_not_null())
    del d
    cols = a.drop("gid", "day", "target", "location_id").columns
    y, size, ideal, _ = info(a)
    ds = lgb.Dataset(
        a.select(cols).to_numpy(),
        label=(y > 0).astype(int),
        weight=np.maximum(y, 1) / ideal,
    )
    params = dict(
        objective="binary",
        num_threads=4,
        learning_rate=0.085,
        num_leaves=13,
        min_data_in_leaf=150,
        feature_fraction=0.8,
        lambda_l2=4,
        verbosity=-1,
        max_bin=64,
        force_col_wise=True,
    )
    m = lgb.train(params, ds, 145)
    print(sorted(zip(m.feature_importance("gain").tolist(), cols), reverse=True)[:12])
    v = data("thin").filter(c("day") == day) if day < 5 else data("test")
    mask = v["ctx0"].is_not_null().to_numpy()
    s = m.predict(v.filter(mask).select(cols).to_numpy(), raw_score=True, num_threads=4)
    a = blend(day)[1]
    b = a.copy()
    b[mask] = s / s.std()
    np.save("ctx" + str(day), b)
    if day < 5:
        metric = info(v)[3]
        print(
            day,
            [
                (w, round(float(metric(a * (1 - w) + b * w).mean()), 6))
                for w in [0, 0.25, 0.5, 0.75, 1]
            ],
        )


if __name__ == "__main__":
    for day in map(int, sys.argv[1]):
        fit(day)
