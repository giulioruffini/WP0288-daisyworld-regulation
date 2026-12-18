"""Vary separation at fixed initial frequency and mean albedo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rechallenge import jobs
from switch import HERE, L0, PERIOD, update, write_csv

FACTORS = (0., .25, .5, .75, .875, 1.)


def comparison(job):
    seed, history, a, levels, _ = job
    rng = np.random.default_rng([288, seed, 202])
    for _ in range(3):
        value = update(a, L0, rng, True)
        if value is None:
            raise RuntimeError("Loss before separation test")
    group = a >= .5
    center = a.mean()
    d, l = a[~group].mean(), a[group].mean()
    pair = np.where(group,l,d)
    rows = []
    for scale in FACTORS:
        x = center+scale*(pair-center)
        assert abs(x.mean()-center)<1e-12
        assert np.unique(x).size==(2 if scale else 1)
        rng = np.random.default_rng([288, seed, 203])
        steps = 0
        for level in levels:
            if update(x, level, rng, False) is None:
                break
            steps += 1
        rows.append(dict(seed=seed, history=history, scale=scale,
                         center=float(center), light_share=float(group.mean()),
                         distance=float(scale*(l-d)), steps=steps,
                         one_season=int(steps>=PERIOD), complete=int(steps==len(levels))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path,default=HERE/"data")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[r for group in pool.map(comparison,jobs(args.data)) for r in group]
    write_csv(args.out,rows)
    for f in FACTORS:
        x=[r for r in rows if r["scale"]==f]
        assert len(x) in (108,113)
        print(f, np.median([r["distance"] for r in x]),
              sum(r["one_season"] for r in x), sum(r["complete"] for r in x))


if __name__=="__main__":
    main()
