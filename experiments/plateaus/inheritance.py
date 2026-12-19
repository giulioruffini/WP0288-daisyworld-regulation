"""Test sustained steps with the shades present at the end of steady light."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

from step import LIGHT, SEEDS, UPDATES, WARM, rng_for, s, temperature, update


def test(job):
    arm, seed = job
    a = np.full(s.N, s.OPT)
    source = rng_for(seed)
    for _ in range(WARM * UPDATES):
        if not update(a, s.L0, source, arm):
            raise RuntimeError("Missing parents during preparation")
    rows = []
    for sign, value in LIGHT.items():
        level = s.L0 * value
        for mutate in (True, False):
            rng = np.random.default_rng([288, 19, 12, 1200, seed])
            b = a.copy()
            trace = []
            for t in range(30 * UPDATES + 1):
                trace.append(temperature(b.mean(), level) - s.TOPT)
                if t == 30 * UPDATES:
                    break
                if arm == "coupled":
                    signal = s.update(b, level, rng, mutate)
                    if signal is None:
                        raise ValueError(f"No parent for {job} at {t}")
                elif arm == "isolated":
                    Ti = temperature(b, level)
                    w = np.maximum(0.0, 1.0 - s.K * (Ti - s.TOPT) ** 2)
                    vacancies = rng.choice(s.N, s.D, replace=False)
                    parent = rng.choice(s.N, s.D, p=w / w.sum())
                    noise = rng.normal(0.0, s.MUT, s.D)
                    b[vacancies] = np.clip(b[parent] + mutate * noise, 0.0, 1.0)
                else:
                    raise ValueError(arm)
            half = np.flatnonzero(abs(np.array(trace)) <= 0.5 * abs(trace[0]))
            rows.append(
                dict(
                    arm=arm,
                    sign=sign,
                    seed=seed,
                    mutation=int(mutate),
                    sd0=a.std(),
                    initial=trace[0],
                    e1=trace[1],
                    e2=trace[2],
                    e10=trace[10],
                    e100=trace[100],
                    e300=trace[300],
                    first_half=half[0] if len(half) else np.nan,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [
            row
            for sub in pool.map(test, product(("coupled", "isolated"), range(SEEDS)))
            for row in sub
        ]
    d = pd.DataFrame(rows)
    d.to_csv(args.out, index=False, mode="x")
    print(d.groupby(["arm", "sign", "mutation"]).first_half.agg(["min", "median", "max", "count"]))


if __name__ == "__main__":
    main()
