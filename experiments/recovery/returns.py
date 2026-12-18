"""Separate a response already present from one acquired during renewed cycles."""
from pathlib import Path
import argparse
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
NOTES = HERE.parent
ROBUST = NOTES / "controls"
STUDIES = NOTES / "checks" / "asymmetric_swing"
sys.path[:0] = [str(ROBUST), str(STUDIES)]
from replay import LAST, SEEDS, STEPS, digest, evaluate, run, sw  # noqa: E402
from bounds import edges  # noqa: E402
from asym import start  # noqa: E402

SWINGS = ((50, 50), (40, 50), (50, 40), (40, 40))
WAIT = 1200  # 120 lifetimes, ten updates per lifetime
LEVELS = {50: .63, 40: .504}  # absolute excursions from L0 = 1.26


def sample(a, seed):
    return dict(sha256=digest(a), **evaluate(a, seed))


def begin(a, light, rng, seed):
    """Count all daisies and the light group at the same 540 pre-update instants."""
    clips, whites = [], []
    for j, level in enumerate(light):
        if j >= STEPS - LAST:
            clips.append(np.count_nonzero(a == 1.))
            whites.append(np.count_nonzero(a >= .5))
        if sw.update(a, level, rng, True) is None:
            return dict(steps=j)
    assert len(clips) == LAST and min(whites) > 0
    return dict(steps=STEPS, **sample(a, seed), **edges(a, 0., 1.),
                at_limit_times=sum(clips), light_times=sum(whites),
                times_with_limit=sum(c > 0 for c in clips))


def restore(a, light, seed, arm):
    """Each intervention starts from its own copy and resets the same stream."""
    x = a.copy()
    if arm == "uniform":
        x.fill(a.mean())
        assert abs(a.mean() - x.mean()) < 1.e-14
    if arm == "steady":
        light = np.full(LAST, sw.L0)
    rng = np.random.default_rng([288, seed, 203])
    temps = []
    for j, level in enumerate(light):
        t = sw.update(x, level, rng, arm != "exact")
        if t is None:
            return dict(steps=j)
        temps.append(t)
    assert len(temps) == LAST
    rms = np.mean((np.array(temps) - sw.TOPT)**2)**.5
    return dict(steps=LAST, **sample(x, seed), rms=rms)


def one(seed):
    trials = {p: start(seed, LEVELS[p[0]], LEVELS[p[1]]) for p in SWINGS}
    rows = []
    for pair, (a, light, rng) in trials.items():
        key = dict(seed=seed, bright=pair[0], dim=pair[1])
        first = begin(a, light, rng, seed)
        rows.append(dict(**key, arm="exposure", **first))
        if first["steps"] != STEPS:
            continue
        rng = np.random.default_rng([288, seed, 202])
        for _ in range(WAIT):
            if sw.update(a, sw.L0, rng, True) is None:
                raise RuntimeError(f"Missed update at mean light in {key}")
        rows.append(dict(**key, arm="before", steps=WAIT, **sample(a, seed)))
        for (u, d), (_, levels, _) in trials.items():
            arms = ["return"]
            if (u, d) == pair:
                arms.extend(("exact", "uniform", "steady"))
            for arm in arms:
                b, c = ("", "") if arm == "steady" else (u, d)
                rows.append(dict(**key, arm=arm, back_bright=b, back_dim=c,
                                 **restore(a, levels[-LAST:], seed, arm)))
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the paired comparisons.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(one, SEEDS, args.destination, args.workers, 5)
