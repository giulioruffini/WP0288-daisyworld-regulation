"""Repeat the 1,200-cycle continuation, letting adults wait through failed draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from step import s, temperature
from cycles import EXTRA

HERE = Path(__file__).resolve().parent
CODE = Path(s.__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fast_cycles"))
from gray_cycles import test_copy


def history(row):
    seed = int(row["seed"])
    label = dict(seed=seed, history=row["history"])
    with np.load(CODE / "data" / "founders.npz") as f:
        x = f["identical_%s_%d_population" % (label["history"], seed)]
    init = test_copy(x, seed)
    assert init["measured"]
    n = s.PERIOD * EXTRA
    original = np.random.default_rng(seed)
    original.normal(s.OPT, 0.02, s.N)
    old = s.weather(original.standard_normal(46 * s.PERIOD), None)
    current = s.weather(np.random.default_rng([288, seed, 201]).standard_normal(n), old[-1])
    smooth = s.L0 + s.AMP * np.sin(2 * np.pi * np.arange(n) / s.PERIOD)
    rng = np.random.default_rng([288, seed, 202])
    missed = []
    block = []
    temp = np.empty(n)
    ss = []
    for j, L in enumerate(smooth * (1 + current)):
        measured = s.update(x, L, rng, True)
        if measured is None:
            measured = temperature(x.mean(), L)
            cool = measured + s.Q * (x.mean() - x.max())
            warm = measured + s.Q * (x.mean() - x.min())
            missed.append(
                dict(
                    **label,
                    update=j,
                    phase=j % s.PERIOD,
                    L=L,
                    noise=current[j],
                    A=x.mean(),
                    temperature=measured,
                    coolest=cool,
                    warmest=warm,
                )
            )
        temp[j] = measured
        if not (j + 1) % s.PERIOD:
            ss.append(s.distribution(x)[0])
        if not (j + 1) % s.LENGTH:
            rms = np.mean((temp[j + 1 - s.LENGTH : j + 1] - s.TOPT) ** 2) ** 0.5
            block.append(
                dict(
                    **label,
                    through=(j + 1) // s.PERIOD,
                    rms=rms,
                    sd=x.std(),
                    A=x.mean(),
                    score=ss[-1],
                )
            )
    indices = np.array([v["update"] for v in missed])
    assert (indices[0] if missed else n) == row["updates"]
    if missed:
        assert abs(float(row["failed_light"]) - missed[0]["L"]) < 1.0e-12
    longest = max(
        (len(g) for g in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)), default=0
    )
    final = test_copy(x, seed)
    stat = dict(
        **label,
        missed=len(missed),
        longest=longest,
        final_unfinished=int(len(missed) > 0 and indices[-1] == n - 1),
        min_score=min(ss),
        initial_pass=init["passed"],
        initial_error=init["after"],
        measured=final["measured"],
        final_pass=final["passed"],
        final_error=final.get("after"),
    )
    return stat, missed, block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    file = args.out / "survival.csv"
    if not file.exists():
        file = HERE / "data" / "survival.csv"
    table = pd.read_csv(file).query('arm=="continued"')
    stats, events, course = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (stat, missed, block) in enumerate(pool.map(history, table.to_dict("records")), 1):
            stats.append(stat)
            events.extend(missed)
            course.extend(block)
            if i % 10 == 0 or i == len(table):
                print(i, len(events), flush=True)
    for x, name in ((stats, "waiting"), (events, "misses"), (course, "continuation")):
        pd.DataFrame(x).to_csv(args.out / (name + ".csv"), index=False, mode="x")
    print(
        pd.DataFrame(stats).drop(columns=["history", "seed"]).agg(["min", "median", "max", "sum"])
    )


if __name__ == "__main__":
    main()
