from cv import *


def blend(day):
    def get(k):
        suffix = "thin" if day != 5 and k != "nn" else ""
        a = np.load(k + suffix + str(day) + ".npy")
        assert np.isfinite(a).all()
        return a / a.std()

    base = (get("lgbover") + get("lgbsem") + 2 * get("catsem")) / 4
    return base, 0.65 * base + 0.35 * get("nn")


if __name__ == "__main__":
    deltas = []
    for day in [3, 4]:
        v = pl.read_parquet(
            "thin_sem.parquet", columns=["day", "gid", "target", "shows"]
        ).filter(c("day") == day)
        _, size, _, metric = info(v)
        b, s = map(metric, blend(day))
        mask = (
            np.maximum.reduceat(v["shows"].to_numpy(), np.r_[0, size.cumsum()[:-1]])
            == 1
        )
        print(
            day, len(b), b.mean(), s.mean(), "single", mask.sum(), (s - b)[mask].mean()
        )
        deltas.extend(s - b)
    print("gain", np.mean(deltas), "SE", np.std(deltas) / len(deltas) ** 0.5)
