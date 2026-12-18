"""Remove patch contrast and compare two growth temperatures at equal turnover."""
import argparse
from itertools import zip_longest
from pathlib import Path

import numpy as np

from returns import LAST, SEEDS, STEPS, digest, run, sw
from replay import starting


def advance(seed, amplitude, fixed, result):
    """Yield the population after each actual batch of 800 replacements."""
    a, light, rng = starting(seed, "gradual", amplitude=amplitude)
    temperatures = []
    first, count = STEPS, 0
    for j, level in enumerate(light):
        # The measured planet always has the albedo of the living surface.
        temperatures.append((sw.S * level * (1. - a.mean()) / sw.SIG)**.25)
        if sw.update(a, level, rng, True, offset=0., clamp=fixed) is None:
            first = min(first, j)
            continue
        count += 1
        yield a
    rms = np.mean((np.array(temperatures[-LAST:]) - sw.TOPT)**2)**.5
    result.update(seed=seed, amplitude=amplitude, growth="gray" if fixed else "living",
                  first_miss=first, replacements=count, missed=STEPS-count,
                  rms=rms, sha256=digest(a), split=sw.snapshot(a, STEPS)["split"])


def one(seed):
    rows = []
    for amplitude in (.36, .504, .63):
        live, gray = {}, {}
        n = 0
        for a, b in zip_longest(advance(seed, amplitude, False, live),
                                advance(seed, amplitude, True, gray)):
            if a is not None and b is not None:
                n += 1
                assert np.array_equal(a, b), (seed, amplitude, n)
        assert n == min(live["replacements"], gray["replacements"])
        for record in (live, gray):
            rows.append(dict(**record, paired_batches=n))
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the paired comparisons.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(one, SEEDS, args.destination, args.workers)
