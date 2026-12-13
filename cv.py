import numpy as np, polars as pl, lightgbm as lgb, sys

c = pl.col


def info(d):
    g = d["gid"].to_numpy()
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    size = np.diff(np.r_[start, len(g)])
    y = d["target"].to_numpy().astype(int)
    r = np.arange(len(g)) - np.repeat(start, size)

    def dcg(s):
        idx = np.lexsort((-s, g))
        return np.add.reduceat(y[idx] * (r < 10) / np.log2(2 + r), start)

    ideal = dcg(y)
    return y, size, np.repeat(ideal, size), lambda s: dcg(s) / ideal


def run(kind, f, days):
    d = pl.read_parquet("train_" + f + ".parquet")
    cols = d.drop("gid", "day", "target").columns
    for day in days:
        a = d.filter(c("day") < day)
        v = (
            d.filter(c("day") == day)
            if day < 5
            else pl.read_parquet("test_" + f + ".parquet")
        )
        X = a.select(cols).to_numpy()
        Z = v.select(cols).to_numpy()
        y, size, ideal, _ = info(a)
        if kind == "cat":
            from catboost import CatBoostClassifier

            m = CatBoostClassifier(
                iterations=350,
                depth=7,
                learning_rate=0.085,
                thread_count=5,
                verbose=100,
                allow_writing_files=False,
            )
            m.fit(X, y > 0, sample_weight=np.maximum(y, 1) / ideal)
            s = m.predict(Z, prediction_type="RawFormulaVal")
        elif kind == "yeti":
            from catboost import CatBoostRanker

            m = CatBoostRanker(
                iterations=180,
                depth=6,
                learning_rate=0.12,
                loss_function="YetiRank:permutations=4",
                thread_count=5,
                verbose=60,
                allow_writing_files=False,
            )
            m.fit(X, y, group_id=a["gid"].to_numpy().astype(int))
            s = m.predict(Z)
        else:
            ds = lgb.Dataset(
                X, label=(y > 0).astype(int), weight=np.maximum(y, 1) / ideal
            )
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
            s = m.predict(Z, raw_score=True, num_threads=5)
            print(sorted(zip(m.feature_importance("gain"), cols), reverse=True)[:15])
        np.save(kind + f + str(day), s)
        if day < 5:
            print(kind, day, info(v)[3](s).mean())


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], map(int, sys.argv[3]))
