"""Test 1,000 additional starts per exposure schedule."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "controls"))
sys.path.insert(0, str(ROOT / "src" / "daisyworld"))
from replay import starting, sw  # noqa: E402


def run(job):
    seed, history = job
    a, levels, rng = starting(seed, history)
    for j, level in enumerate(levels):
        if sw.update(a, level, rng, True) is None:
            return dict(seed=seed, history=history, steps=j, complete=0, split="", spread="")
    return dict(seed=seed, history=history, steps=len(levels), complete=1,
                split=int(sw.distribution(a)[0] > .35), spread=float(a.std()))


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    jobs = [(s, h) for h in ("gradual", "late") for s in range(7, 1107)]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(run, jobs, chunksize=20))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    status = {(int(r["seed"]), r["history"]): int(r["steps"]) for r in csv.DictReader(open(ROOT / "src/daisyworld/data/gray/status.csv"))}
    same = sum(status[(r["seed"], r["history"])] == r["steps"] for r in rows if r["seed"] < 107)
    print(f"first 100 starts: {same} of 200 stopping times equal the paper's archive")
    for h, name in (("gradual", "gradual increase"), ("late", "delayed increase")):
        for lo, hi, label in ((7, 107, "the paper's 100"), (107, 1107, "1,000 new starts")):
            x = [r for r in rows if r["history"] == h and lo <= r["seed"] < hi]
            k = sum(r["complete"] for r in x)
            split = sum(r["split"] == 1 for r in x)
            a, b = wilson(k, len(x))
            print(f"{name:17s} {label:17s} complete {k:4d} of {len(x):4d} ({100*k/len(x):.1f}%, 95% interval {a:.1f} to {b:.1f}); two groups in {split} of the {k}")


if __name__ == "__main__":
    main()
