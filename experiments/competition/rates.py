"""Compare 4- and 100-lifetime cycles at equal amplitude and age.

The same gray founders and random streams are used under both thermal
laws and both periods. Only the response during exposure is measured.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from slow import NSEED, s, temperature, update


def trial(job):
    period, arm, seed = job
    rng = np.random.default_rng([290, 1219, seed])
    a = np.full(s.N, s.OPT)
    start = 4000
    t = np.arange(2*start)
    light = s.L0 * .5 * np.minimum(1., t/start) * np.sin(2*np.pi*(t%period)/period) + s.L0
    means = np.empty(len(t))
    for j, L in enumerate(light):
        means[j] = a.mean()
        if not update(a, L, rng, arm):
            raise RuntimeError(f"No parent for {job} at update {j}")
    # Temperature is recorded before each replacement, over complete cycles.
    live = temperature(means[start:], light[start:])
    gray = temperature(s.OPT, light[start:])
    return dict(period=period, arm=arm, seed=seed, updates=len(t), scored=len(live),
                rms=np.sqrt(np.mean((live - s.TOPT)**2)),
                fixed=np.sqrt(np.mean((gray - s.TOPT)**2)),
                end_A=a.mean(), end_sd=a.std(),
                split=int(s.distribution(a)[0] > .35))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = list(product((1000, 40), ("coupled", "isolated"), range(NSEED)))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial, jobs))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
