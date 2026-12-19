"""Measure the contribution of temperature feedback and competition to slow tracking."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src" / "daisyworld"))
import switch as s

PERIOD = 1000
NSEED = 16
ARMS = ("coupled", "reference", "constant", "lottery", "site", "isolated", "private")


def levels():
    t = np.arange(12001)
    return s.L0 + .12*s.L0*np.minimum(1.,t/4000)*np.sin(2*np.pi*(t%PERIOD)/PERIOD)


def update(a, level, rng, arm):
    """Use exactly the same random death, parent and mutation streams in each arm."""
    if arm in ("coupled", "reference", "constant"):
        if arm == "constant":
            level = s.L0
        return s.update(a, level, rng, True, clamp=(arm != "coupled")) is not None
    if arm == "isolated":
        local = temperature(a, level)
    elif arm == "private":
        local = temperature(s.OPT, level) + s.Q*(s.OPT-a)
    elif arm not in ("lottery", "site"):
        raise ValueError(arm)
    if arm in ("isolated", "private"):
        weight = np.maximum(0., 1-s.K*(local-s.TOPT)**2)
        total = weight.sum()
        if total < 1.e-9:
            return False
        prob = weight/total
    else:
        prob = UNIFORM
    deaths = rng.choice(s.N, s.D, replace=False)
    parents = rng.choice(s.N, s.D, p=prob)
    noise = rng.normal(0, s.MUT, s.D)
    if arm == "site":
        parents = deaths
    a[deaths] = np.clip(a[parents] + noise, 0, 1)
    return True


UNIFORM = np.full(s.N, 1. / s.N)


def temperature(A, L):
    return (s.S * L * (1-A) / s.SIG)**.25


def trial(job):
    """The last census follows 12,000 updates at the return to mean light."""
    arm, seed = job
    L = levels()
    a = np.full(s.N, s.OPT)
    rng = np.random.default_rng([288, 19, 12, 1000, seed])
    trace = np.empty((len(L), 2))
    snapshots = []
    for t, light in enumerate(L):
        trace[t] = a.mean(), a.var()
        if t % 50 == 0:
            snapshots.append(np.histogram(a, bins=50, range=(0., 1.))[0])
        if t < len(L)-1 and not update(a, light, rng, arm):
            raise RuntimeError(f"No parent at update {t} in {job}")
    # Temperature uses the real albedo under *all* growth rules.
    errors = temperature(trace[:, 0],L)-s.TOPT
    sl = slice(-4001, -1)
    row = dict(history="weak", arm=arm, seed=seed, updates=t, complete=1,
               rms=np.mean(errors[sl]**2)**.5,
               fixed=np.mean((temperature(s.OPT,L[sl])-s.TOPT)**2)**.5,
               end_A=trace[-1,0], end_sd=trace[-1,1]**.5, error_end=errors[-1],
               split=int(s.distribution(a)[0]>.35))
    return row, trace[::10], np.asarray(snapshots, dtype=np.int16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(arm, seed) for arm in ARMS for seed in range(NSEED)]
    rows = []
    arrays = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for row, trace, hist in pool.map(trial, jobs):
            rows.append(row)
            prefix = f"{row['arm']}_{row['seed']}"
            arrays[prefix + "_trace"] = trace
            arrays[prefix + "_hist"] = hist
    with (args.out / "slow.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out/"slow.npz", **arrays)


if __name__ == "__main__":
    main()
