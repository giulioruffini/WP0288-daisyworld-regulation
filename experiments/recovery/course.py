"""Trace recovery with withdrawal time and replace the recorded fluctuations."""
import argparse
from pathlib import Path

import numpy as np

from history import NEW
from returns import LAST, SEEDS, STEPS, WAIT, restore, run, sample, sw
from replay import starting

DATES = range(0, sw.LENGTH + 1, 150)
BINS = 30


def fresh(seed):
    """Keep the original sinusoid. Draw a new realization of its fluctuations."""
    rng = np.random.default_rng([288, seed, 206])
    noise = sw.weather(rng.normal(0, 1, STEPS), None)
    sine = np.sin(2 * np.pi * np.arange(STEPS) / sw.PERIOD)
    return ((sw.L0 + .504 * sine) * (1. + noise))[-LAST:]


def one(seed):
    recorded = starting(seed, "gradual", amplitude=.504)[1][-LAST:]
    new = fresh(seed)
    rows = []
    for arm, amp in (("cycles", .504), ("control", 0.)):
        a, light, rng = starting(seed, "gradual", amplitude=amp)
        for level in light:
            if sw.update(a, level, rng, True) is None:
                raise RuntimeError(f"Exposure interrupted for {seed}, {arm}")
        rng = np.random.default_rng([288, seed, 202])
        for t in range(sw.LENGTH + 1):
            if t and sw.update(a, sw.L0, rng, True) is None:
                raise RuntimeError(f"Withdrawal interrupted for {seed}, {arm}")
            if t not in DATES:
                continue
            row = dict(seed=seed, history=arm, wait=t, **sample(a, seed))
            if t == WAIT:
                counts = np.histogram(a, bins=BINS, range=(0., 1.))[0]
                row.update({f"bin{i:02}": n for i, n in enumerate(counts)})
            for name, levels in (("recorded", recorded), ("fresh", new)):
                if name == "fresh" and t not in (WAIT, sw.LENGTH):
                    continue
                result = restore(a, levels, seed, "return")
                for key in ("steps", "sha256", "split", "rapid"):
                    row[name + "_" + key] = result.get(key)
            rows.append(row)
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for data verification.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(one, [*SEEDS, *NEW], args.destination, args.workers, 10)
