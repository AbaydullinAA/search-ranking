"""Run in a new directory alongside the extracted competition files.
Use python solve_v5.py for submission and add --validate for the two holdouts.
"""

import os, subprocess, sys

os.environ["POLARS_MAX_THREADS"] = "5"


def call(name, *args):
    subprocess.run([sys.executable, "-u", name + ".py", *args], check=True)


for stage in [
    "features",
    "extra",
    "enrich",
    "repeat",
    "thin",
    "chrono",
    "overlap",
    "vectors",
]:
    call(stage)
days = "435" if "--validate" in sys.argv else "5"
call("experiment", "lgb", "over", days)
call("experiment", "lgb", "sem", days)
call("experiment", "cat", "sem", days)
call("neural", days)
call("lexical")
call("context5")
call("ctxfit", days)
call("nnlex", days)
if "--validate" in sys.argv:
    call("blend5")
call("finish5")
