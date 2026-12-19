"""Step changes after prior exposure to steady light and from identical founders.

The simulator is shared with the slow-cycle study. Every trace includes
the state before the change and the state after the last replacement.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
SLOW = HERE.parent / "competition"
sys.path.insert(0, str(SLOW))
from slow import s, update, temperature

ARMS = ("coupled", "isolated", "private", "reference")
LIGHT = dict(brighter=1.12, dimmer=0.88)
SEEDS = 16
BINS = 200
WARM = 1200
END = 4000
STRIDE = 5
UPDATES = 10


def record(a, light, rng, arm, duration):
    trace = np.empty((1 + duration // STRIDE, 6))
    counts = np.empty((len(trace), BINS), dtype=np.int16)
    early = []
    date = 0
    complete = True
    for t in range(duration * UPDATES + 1):
        if t % UPDATES == 0 and t <= 300 * UPDATES:
            early.append(a.mean())
        if t % (UPDATES * STRIDE) == 0:
            A = a.mean()
            trace[date] = (
                A,
                a.std(),
                temperature(A, light) - s.TOPT,
                (a == 0.0).mean(),
                (a == 1.0).mean(),
                int(s.distribution(a)[0] > 0.35),
            )
            counts[date] = np.bincount(np.minimum((BINS * a).astype(int), BINS - 1), minlength=BINS)
            date += 1
        if t == duration * UPDATES:
            break
        if not update(a, light, rng, arm):
            complete = False
            break
    return dict(
        trace=trace[:date],
        counts=counts[:date],
        early=np.asarray(early),
        updates=t,
        complete=complete,
    )


def rng_for(seed):
    return np.random.default_rng([288, 19, 12, 1000, seed])


def group(job):
    out, arm, seed = job
    gray = np.full(s.N, s.OPT)
    a = gray.copy()
    warm = record(a, s.L0, rng_for(seed), arm, WARM)
    ans = {}

    def append(key, data):
        for suffix, value in data.items():
            ans[f"{key}_{suffix}"] = value

    append("warm", warm)
    for start, state in (("grown", a), ("direct", gray)):
        if start == "grown" and not warm["complete"]:
            continue
        for sign, factor in LIGHT.items():
            rng = (
                rng_for(seed)
                if start == "direct"
                else np.random.default_rng([288, 19, 12, 1200, seed])
            )
            result = record(state.copy(), s.L0 * factor, rng, arm, END)
            append(f"{start}_{sign}", result)
    file = out / f"{arm}_{seed:02}.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, **ans)
    return arm, seed, [key for key, x in ans.items() if key.endswith("complete") and not x]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(args.out, arm, seed) for seed, arm in product(range(args.seeds), ARMS)]
    begin = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, done in enumerate(as_completed([pool.submit(group, j) for j in jobs]), 1):
            print(i, done.result(), round(time.perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    main()
