"""Recompute the permanent steps, cyclic continuations and recorded-climate tests.

Use a new folder. Intermediate population files remain available for the
independent audit of the dates of the first response.
"""

from argparse import ArgumentParser
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    target = args.out.resolve()
    target.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    workers = ["--workers", str(args.workers)]
    start = time.monotonic()

    def run(name, *arguments):
        print(f"Starting {name} after {time.monotonic() - start:.1f} seconds.", flush=True)
        cmd = [sys.executable, HERE / f"{name}.py", *arguments]
        subprocess.run(cmd, check=True, env=env, cwd=HERE)

    data = target / "data"
    steps = target / "steps"
    run("step", steps, *workers)
    run("measure", steps, data)
    run("audit", steps, data / "audit.csv", *workers)
    run("matched", data, *workers)
    run("inheritance", data / "inheritance.csv", *workers)
    run("trained", target / "trained", *workers)
    run("collect", "trained", target / "trained", data)
    run("cycles", target / "cycles", *workers)
    for condition in ("main", "periods"):
        run("collect", condition, target / "cycles", data)
    run("wait", data, *workers)
    run("offset", data / "offset.csv", *workers)
    run("recordings", data / "recording.csv", *workers)
    run("balance", target / "balance")
    for item in ("balance.csv", "balance.npz"):
        shutil.copyfile(target / "balance" / item, data / item)
    for name in ("width", "neutral"):
        run(name, data / f"{name}.csv")
    run("relax", data)
    run("check", "--data", data)
    print(f"Completed all runs in {time.monotonic() - start:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
