"""Replay the last 18 seasons after different times at constant light."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from switch import HERE, LENGTH, L0, OPT, PERIOD, snapshot, update, write_csv

TIMES = (0, 3, 10, 30, 60, 120, 240, 450, 600, 900, 1200, 1500, 1800, LENGTH)


def match_mean(a):
    mu = a.mean()
    if mu > OPT:
        factor = OPT/mu
        b = a*factor
    else:
        factor = (1-OPT)/(1-mu)
        b = 1-(1-a)*factor
    assert 0 < factor <= 1 and abs(b.mean()-OPT) < 1e-12
    return b, factor


def challenge(a, seed, levels):
    x = a.copy()
    rng = np.random.default_rng([288, seed, 203])
    for j, level in enumerate(levels):
        if update(x, level, rng, True) is None:
            return j
    return len(levels)


def trial(job):
    seed, history, pop, levels, expected = job
    assert len(levels) == 18 * PERIOD
    rows = []
    for arm in ("constant", "no_mutation", "two_shades"):
        rng = np.random.default_rng([288, seed, 202])
        a = pop.copy()
        if arm == "two_shades":
            group = a >= .5
            a = np.where(group, a[group].mean(), a[~group].mean())
        for t in range(LENGTH+1):
            if t > 0:
                temperature = update(a, L0, rng, arm=="constant")
                if temperature is None:
                    raise RuntimeError("Loss under constant light")
            if t not in TIMES or (arm != "constant" and t < LENGTH):
                continue
            if t == LENGTH:
                for k, v in expected[arm].items():
                    assert abs(snapshot(a, t)[k]-v) < 1e-12
            for matched in (0, 1):
                b, factor = match_mean(a) if matched else (a, 1.)
                steps = challenge(b, seed, levels)
                if arm == "constant" and not matched and t == LENGTH:
                    assert steps == expected["abrupt"]
                rows.append(dict(seed=seed, history=history, arm=arm, matched=matched,
                                 factor=float(factor), **snapshot(b, t), steps=steps,
                                 one_season=int(steps>=PERIOD), complete=int(steps==len(levels))))
    return rows


def jobs(data):
    lookup = {}
    with (data/"outcomes.csv").open() as f:
        for r in csv.DictReader(f):
            key = int(r['seed']), r['history']
            info = lookup.setdefault(key, {})
            if r["arm"] == "abrupt":
                info["abrupt"] = int(r["steps"])
            if r["arm"] in ("constant", "no_mutation", "two_shades"):
                info[r["arm"]] = {k:float(r[k]) for k in ("mean", "sd", "score", "central")}
    assert len(lookup) in (108,113)
    with np.load(data/"trajectories.npz") as archive:
        for (seed, history), info in lookup.items():
            key = f"{history}_{seed}_"
            yield seed, history, archive[key+"population"], archive[key+"L"], info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=HERE/"data")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for result in pool.map(trial, jobs(args.data)) for r in result]
    assert len(rows) in (108*2*(len(TIMES)+2),113*2*(len(TIMES)+2))
    write_csv(args.out,rows)
    for t in TIMES:
        values = [r for r in rows if r["generation"]==t and r["arm"]=="constant"]
        print(t, [(sum(r["one_season"] for r in values if r["matched"]==j),
                   sum(r["complete"] for r in values if r["matched"]==j)) for j in (0,1)])


if __name__=="__main__":
    main()
