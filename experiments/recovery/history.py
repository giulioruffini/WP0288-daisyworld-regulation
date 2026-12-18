"""Compare exposed and unexposed populations of equal age after steady light."""
import argparse
from pathlib import Path

import numpy as np

from returns import LAST, SEEDS, STEPS, WAIT, restore, run, sample, sw
from replay import starting
from rechallenge import match_mean

NEW = range(2026121700, 2026121800)


def one(seed):
    trials = {name: starting(seed, "gradual", amplitude=amp)
              for name, amp in (("cycles", .504), ("control", 0.))}
    replay = trials["cycles"][1][-LAST:]
    rows = []
    for arm, (a, light, rng) in trials.items():
        key = dict(seed=seed, history=arm)
        for j, level in enumerate(light):
            if sw.update(a, level, rng, True) is None:
                rows.append(dict(**key, stage="exposure", steps=j))
                break
        else:
            rows.append(dict(**key, stage="exposure", steps=STEPS, **sample(a, seed)))
            wait = np.random.default_rng([288, seed, 202])
            for t in range(1, sw.LENGTH + 1):
                if sw.update(a, sw.L0, wait, True) is None:
                    rows.append(dict(**key, stage="stopped", steps=t-1))
                    break
                if t not in (WAIT, sw.LENGTH):
                    continue
                rows.append(dict(**key, stage="before", wait=t, steps=t, **sample(a, seed)))
                b, fraction = match_mean(a)
                for x, matched, factor in ((a, 0, 1.), (b, 1, fraction)):
                    rows.append(dict(**key, stage="return", wait=t, matched=matched,
                                     factor=factor, **restore(x, replay, seed, "return")))
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the paired comparisons.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(one, [*SEEDS, *NEW], args.destination, args.workers, 10)
