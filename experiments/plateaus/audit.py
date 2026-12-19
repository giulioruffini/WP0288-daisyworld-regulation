"""Independently verify when the temperature error first halves.

Generate all 16 preparations and check the first 400 lifetimes from both
starting populations. Extend seed 0 to all 4,000 lifetimes in each direction
for both starts. All dates in the output CSV count updates.
"""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd

from step import ARMS, LIGHT, SEEDS

N, K, Q, T0, S, SIGMA, L0 = 8000, 0.003265, 20.0, 295.5, 917.0, 5.67e-8, 1.26
GRAY = 1 - T0**4 * SIGMA / (S * L0)
RECORD = 4000


def repeat(a, arm, L, r, count, trace, bins):
    # Reconstruct the changed light, growth and parent selection from scratch.
    ref = T0 * (L / L0) ** 0.25
    physical = (S * L / SIGMA) ** 0.25
    temps = []
    for t in range(count + 1):
        A = np.mean(a)
        T = (S * L * (1 - A) / SIGMA) ** 0.25
        temps.append(T)
        if t % 50 == 0:
            it = t // 50
            assert np.max(np.abs(np.array([A, np.std(a), T - T0]) - trace[it, :3])) < 5e-12
            assert (np.histogram(a, bins=200, range=(0.0, 1.0))[0] == bins[it]).all()
        if t == count:
            break
        if arm == "coupled":
            local = T + Q * (A - a)
        if arm == "reference":
            local = ref + Q * (A - a)
        if arm == "private":
            local = ref + Q * (GRAY - a)
        if arm == "isolated":
            local = physical * (1 - a) ** 0.25
        w = (1 - K * (local - T0) ** 2).clip(min=0.0)
        assert w.sum() >= 1.0e-9
        vac = r.choice(N, 800, replace=False)
        q = np.cumsum(w / w.sum())
        parents = np.searchsorted(q / q[-1], r.random(800), side="right")
        a[vac] = (a[parents] + 0.008 * r.standard_normal(800)).clip(0, 1)
    return np.array(temps) - T0


def check(job):
    file, arm, seed = job

    def stream(code):
        return np.random.default_rng([288, 19, 12, code, seed])

    result = []
    with np.load(file / f"{arm}_{seed:02}.npz") as z:
        warm = np.full(N, GRAY)
        repeat(warm, arm, L0, stream(1000), 12000, z["warm_trace"], z["warm_counts"])
        for sign, value in LIGHT.items():
            for initial in ("grown", "direct"):
                key = initial + "_" + sign
                a = warm.copy() if initial == "grown" else np.full(N, GRAY)
                rng = stream(1200 if initial == "grown" else 1000)
                count = 40000 if seed == 0 else RECORD
                err = repeat(a, arm, L0 * value, rng, count, z[key + "_trace"], z[key + "_counts"])
                halves = np.flatnonzero(abs(err) <= abs(err[0]) / 2)
                result.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        sign=sign,
                        start=initial,
                        updates=count,
                        first_half=(halves[0] if len(halves) else np.nan),
                        initial=err[0],
                        e1=err[1],
                        e2=err[2],
                        e10=err[10],
                        e100=err[100],
                        e1000=err[1000],
                        e4000=err[4000],
                    )
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    args = parser.parse_args()
    jobs = [(args.input, arm, seed) for seed, arm in product(range(args.seeds), ARMS)]
    data = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rows in enumerate(pool.map(check, jobs), 1):
            data.extend(rows)
            print(i, rows[0]["arm"], rows[0]["seed"], flush=True)
    table = pd.DataFrame(data)
    table.to_csv(args.output, index=False, mode="x")
    print(table.groupby(["arm", "sign", "start"]).first_half.median() / 10)


if __name__ == "__main__":
    main()
