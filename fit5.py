from blend4 import *


def data(src):
    a = pl.read_parquet(src + "_sem.parquet")
    x = pl.read_parquet(src + "_lex.parquet")
    return a.hstack(x)


def fit(day, mode):
    d = data("train")
    a = d.filter(c("day") < day)
    del d
    cols = a.drop("gid", "day", "target", "location_id").columns
    y, size, ideal, _ = info(a)
    X = a.select(cols).to_numpy()
    w = np.maximum(y, 1) / ideal
    del a
    if mode == "lex":
        ds = lgb.Dataset(X, label=(y > 0).astype(int), weight=w)
        params = dict(
            objective="binary",
            num_threads=5,
            learning_rate=0.07,
            num_leaves=19,
            min_data_in_leaf=200,
            feature_fraction=0.66,
            lambda_l2=5,
            verbosity=-1,
            max_bin=80,
            force_col_wise=True,
        )
        m = lgb.train(params, ds, 180)
        print(
            sorted(zip(m.feature_importance("gain").tolist(), cols), reverse=True)[:16]
        )

        def predict(z):
            return m.predict(z, raw_score=True, num_threads=5)

    else:
        from catboost import CatBoostClassifier

        m = CatBoostClassifier(
            iterations=280,
            depth=7,
            learning_rate=0.1,
            thread_count=5,
            verbose=100,
            allow_writing_files=False,
        )
        m.fit(X, y > 0, sample_weight=w)

        def predict(z):
            return m.predict(z, prediction_type="RawFormulaVal")

    del X
    v = data("thin").filter(c("day") == day) if day < 5 else data("test")
    s = predict(v.select(cols).to_numpy())
    np.save(mode + str(day), s)
    if day < 5:
        report(v, day, s)


def report(v, day, s):
    m = info(v)[3]
    a = blend(day)[1]
    b = s / s.std()
    print(
        day,
        "V4",
        m(a).mean(),
        [
            (w, round(float(m(a * (1 - w) + b * w).mean()), 6))
            for w in [0.2, 0.4, 0.6, 1]
        ],
    )


if __name__ == "__main__":
    for day in map(int, sys.argv[2]):
        fit(day, sys.argv[1])
