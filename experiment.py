from cv import *


def train(kind, day, version="time"):
    d = pl.read_parquet("train_" + version + ".parquet")
    cols = d.drop("gid", "day", "target").columns
    a = d.filter(c("day") < day)
    v = (
        d.filter(c("day") == day)
        if day < 5
        else pl.read_parquet("test_" + version + ".parquet")
    )
    X = a.select(cols).to_numpy()
    y, size, ideal, _ = info(a)
    del a, d
    w = np.maximum(y, 1) / ideal
    if kind == "cat":
        from catboost import CatBoostClassifier

        m = CatBoostClassifier(
            iterations=320,
            depth=7,
            learning_rate=0.09,
            thread_count=5,
            verbose=100,
            allow_writing_files=False,
        )
        m.fit(X, y > 0, sample_weight=w)

        def predict(z):
            return m.predict(z, prediction_type="RawFormulaVal")

    else:
        ds = lgb.Dataset(X, label=(y > 0).astype(int), weight=w)
        params = dict(
            objective="binary",
            num_threads=5,
            learning_rate=0.07,
            num_leaves=19,
            min_data_in_leaf=250,
            feature_fraction=0.84,
            lambda_l2=5,
            verbosity=-1,
            max_bin=100,
            force_col_wise=True,
        )
        m = lgb.train(params, ds, 180)
        print(
            sorted(zip(m.feature_importance("gain").tolist(), cols), reverse=True)[:12]
        )

        def predict(z):
            return m.predict(z, raw_score=True, num_threads=5)

    del X
    for thin in ([False, True] if day < 5 else [False]):
        z = (
            pl.read_parquet("thin_" + version + ".parquet").filter(c("day") == day)
            if thin
            else v
        )
        assert z["gid"].equals(v["gid"])
        s = predict(z.select(cols).to_numpy())
        np.save(kind + version + ("thin" if thin else "") + str(day), s)
        if day < 5:
            print(kind, version, day, thin, info(v)[3](s).mean())


if __name__ == "__main__":
    for day in map(int, sys.argv[3]):
        train(sys.argv[1], day, sys.argv[2])
