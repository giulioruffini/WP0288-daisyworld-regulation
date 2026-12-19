"""Does the cold bias of a fixed gray thermometer contribute to drift?"""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from step import SEEDS, rng_for, s, temperature

PERIOD, RAMP = 1000, 4000
BLOCKS = 20
CASES = ("original", "centered", "reversed")


def trial(seed):
    a0 = np.full(s.N, s.OPT)
    state = rng_for(seed)
    t = np.arange(RAMP + PERIOD)
    light = s.L0 + 0.12 * s.L0 * np.minimum(1.0, t / RAMP) * np.sin(
        2 * np.pi * (t % PERIOD) / PERIOD
    )
    for L in light[:RAMP]:
        if s.update(a0, L, state, True, clamp=True) is None:
            raise ValueError(f"Stop during amplitude increase, seed {seed}")
    full = light[RAMP:]
    d = temperature(s.OPT, full) - s.TOPT
    rows = []
    for m, name in enumerate(CASES):
        a = a0.copy()
        rng = deepcopy(state)
        # Input to the fixed gray reference only. Reconstruct the physical
        # measurement from the actual light and reflectivity below.
        seen = full if m == 0 else s.L0 * (1 + (d - m * d.mean()) / s.TOPT) ** 4
        np.testing.assert_allclose(
            temperature(s.OPT, seen) - s.TOPT, d - m * d.mean(), atol=2.0e-12, rtol=0.0
        )
        for block in range(1, BLOCKS + 1):
            means = np.empty(RAMP)
            for i in range(RAMP):
                means[i] = a.mean()
                if s.update(a, seen[i % PERIOD], rng, True, clamp=True) is None:
                    raise RuntimeError(f"No parent for {seed}, {name}, {block}, {i}")
            err = temperature(means, np.tile(full, RAMP // PERIOD)) - s.TOPT
            rows.append(
                dict(
                    seed=seed,
                    setting=name,
                    block=block,
                    mean_input=(1 - m) * d.mean(),
                    mean_albedo=means.mean(),
                    end_A=a.mean(),
                    end_sd=a.std(),
                    rms=np.sqrt((err**2).mean()),
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, series in enumerate(pool.map(trial, range(SEEDS))):
            rows.extend(series)
            print(i, "done", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(args.out, index=False, mode="x")
    at = data[data.block.isin([2, 10, 15, 20])]
    print(
        at.groupby(["setting", "block"])
        .agg(
            {
                "mean_input": "mean",
                "rms": "median",
                "end_A": ["min", "median", "max"],
                "mean_albedo": "median",
            }
        )
        .round(5)
    )


if __name__ == "__main__":
    main()
