from cv import *
from pathlib import Path
import subprocess
from blend5 import result


def finish():
    keys = ["search_id", "item_id"]
    test = pl.read_parquet("test.parquet", columns=keys).with_columns(
        pl.Series("score", result(5))
    )
    sample = pl.read_csv("sample_submission.csv").select(keys)
    out = sample.join(test, on=keys, how="left", validate="1:1", maintain_order="left")
    assert out.height == test.height and np.isfinite(out["score"].to_numpy()).all()
    out.write_csv("submission-v5.csv")
    subprocess.run(
        [
            sys.executable,
            "pack_submission.py",
            "submission-v5.csv",
            "--candidates",
            "test.csv.gz",
            "--output",
            "submission-top10-v5.txt",
        ],
        check=True,
    )


if __name__ == "__main__":
    finish()
