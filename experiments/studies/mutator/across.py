"""Compare inherited and fixed mutation sizes over four consecutive irradiance regimes.
Run across.py OUTPUT.csv. The twelve random streams are paired across treatments."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pilot
import robust
from pilot import sw, N, D, L0, TOPT, START, LOW, HIGH, COPY

REGIMES = (("steady", 6000), ("3 lifetimes", 9000), ("20 lifetimes", 9000), ("steady again", 6000))
FIXED = (.002, .004, .008, .016, .032, .064, .128, .2)
VERSIONS = [("heritable", None)] + [(f"fixed {x:g}", x) for x in FIXED]


def light():
    t = np.arange(9000)
    fast = L0 + .63 * np.minimum(1., t / 3600) * np.sin(2 * np.pi * t / 30)
    slow = L0 + .63 * np.sin(2 * np.pi * t / 200)
    return np.concatenate([np.full(6000, L0), fast, slow, np.full(6000, L0)])


def run(job):
    version, fixed, mode, seed = job
    rng = np.random.default_rng([2026, 1218, 9, seed])                 # the same stream for every version
    a = np.full(N, sw.OPT)
    m = np.full(N, START if fixed is None else fixed)
    levels = light()
    temps, done = np.empty(len(levels)), np.empty(len(levels), bool)
    ends = np.cumsum([n for _, n in REGIMES])
    sizes = []
    for j, level in enumerate(levels):
        A = a.mean()
        T = (sw.S * level * (1 - A) / sw.SIG) ** .25
        temps[j] = T
        w = np.maximum(0., 1 - sw.K * (T + sw.Q * (A - a) - TOPT) ** 2)
        total = w.sum()
        done[j] = total >= 1e-9
        if done[j]:
            deaths = rng.choice(N, D, replace=False)
            parents = rng.choice(N, D, p=w / total)
            shade = robust.bound(a[parents] + rng.normal(0, 1, D) * m[parents], mode)
            copy = rng.normal(0, 1, D)
            a[deaths] = shade
            if fixed is None:
                m[deaths] = np.clip(m[parents] * np.exp(COPY * copy), LOW, HIGH)
        if j + 1 in ends:
            sizes.append(float(np.exp(np.log(m).mean())))
    row = dict(version=version, shades=mode, seed=seed)
    start = 0
    for (name, n), size in zip(REGIMES, sizes):
        half = slice(start + n // 2, start + n)
        row[f"error: {name}"] = float(np.sqrt(np.mean((temps[half] - TOPT) ** 2)))
        row[f"skipped: {name}"] = int((~done[start:start + n]).sum())
        row[f"size: {name}"] = size
        start += n
    row["error: all"] = float(np.sqrt(np.mean(np.concatenate(
        [(temps[s + n // 2:s + n] - TOPT) ** 2 for s, n in zip(np.r_[0, ends[:-1]], [n for _, n in REGIMES])]))))
    row["skipped: all"] = int((~done).sum())
    return row


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    jobs = [(v, f, mode, s) for mode in ("clip", "reflect") for v, f in VERSIONS for s in pilot.SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs, chunksize=1))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = [n for n, _ in REGIMES]
    for mode in ("clip", "reflect"):
        print(f"shades {mode}ed at 0 and 1; medians over 12 histories; error in the second half of each regime (K); runs with no skipped update")
        print(f"{'version':>12s} " + " ".join(f"{n:>13s}" for n in names) + f" {'all regimes':>12s} {'no skip':>8s}   size at the end of each regime")
        for v, _ in VERSIONS:
            x = [r for r in rows if r["version"] == v and r["shades"] == mode]
            med = lambda k: float(np.median([r[k] for r in x]))
            sizes = "  ".join(f"{med('size: ' + n):.4f}" for n in names) if v == "heritable" else ""
            print(f"{v:>12s} " + " ".join(f"{med('error: ' + n):>13.2f}" for n in names) + f" {med('error: all'):>12.2f} "
                  f"{sum(r['skipped: all'] == 0 for r in x):>5d}/12   {sizes}")
        print()


if __name__ == "__main__":
    main()
