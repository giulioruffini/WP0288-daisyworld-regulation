"""Replay the nine irradiance histories from gray and save individual albedos.

The simulation uses the paper's replacement rule, including the stopping rule.
It saves the state just after exposure and the state after a lifetime at mean
irradiance. Both are unaltered. Matching the means is a separate calculation.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "levels"))
from excursions import sw, schedule, histogram, STEPS as LIMIT, RISE  # noqa: E402

PILOT_ARMS = ("steady", "noise", "slow", "smooth", "alternating", "combined", "levels3", "levels5")
ARMS = PILOT_ARMS[:5] + ("strong",) + PILOT_ARMS[5:]
SEEDS = tuple(range(22001, 22049))
EXPLORATORY = tuple(range(21001, 21049))
STEPS = RISE + 18 * 30
WINDOW = 200
PREP = 10
BINS = 40
AMP = 0.24
RATIO = 1.54
assert (sw.N, sw.D, sw.MUT, sw.L0, LIMIT, RISE) == (8000, 800, 0.008, 1.26, 6000, 1800)


def irradiance(name, seed, pilot=False):
    duration = LIMIT if pilot else STEPS
    period = 200 if pilot else 180
    if name.startswith("levels"):
        return schedule(int(name[-1]), 2, 3, RATIO, seed)[0]
    if name == "steady":
        return np.full(LIMIT, sw.L0)
    if name == "noise":
        rng = np.random.default_rng([288, 181201, seed])
        return sw.L0 * (1 + sw.weather(rng.normal(size=LIMIT), None))

    t = np.arange(LIMIT)
    amp = 0.40 if name == "strong" else AMP
    rise = amp * np.minimum(1.0, t / RISE)
    slow = np.sin(2 * np.pi * (t % period) / period)
    wave = np.sin(2 * np.pi * np.arange(30) / 30)
    wave[15] = 0.0
    smooth = wave[t % 30]
    if name in ("smooth", "alternating", "strong"):
        series = sw.L0 * (1 + rise * smooth)
        if name == "alternating":
            # Use the same within-cycle permutation as the order experiment.
            j = np.arange(30)
            a = np.arange(2, 15, 2)
            j[a], j[a + 15] = j[a + 15].copy(), j[a].copy()
            before = series.reshape(-1, 30)
            after = before[:, j]
            np.testing.assert_array_equal(np.sort(before, axis=1), np.sort(after, axis=1))
            series = after.ravel()
    elif name == "slow":
        series = sw.L0 * (1 + rise * slow)
    elif name == "combined":
        series = sw.L0 * (1 + rise * (smooth + slow) / np.sqrt(2))
    else:
        raise ValueError(name)
    full = series[RISE:duration] / sw.L0 - 1
    assert abs(full.mean()) < 1e-14 and abs(full.std() - amp / np.sqrt(2)) < 1e-14
    return series


def expose(job):
    name, seed = job
    light = irradiance(name, seed)
    rng = np.random.default_rng([288, 181202, seed])
    x = np.full(sw.N, sw.OPT)
    bins = np.zeros((WINDOW, BINS), dtype=np.uint16)
    for i, level in enumerate(light[:STEPS]):
        if i >= STEPS - WINDOW:
            bins[i - (STEPS - WINDOW)] = histogram(x, BINS)
        if sw.update(x, level, rng, True) is None:
            return i, bins, x, x, i
    # Preparation changes only a separate copy. Continue from the evolution stream itself.
    test_rng = np.random.default_rng([288, 181203, seed])
    y = x.copy()
    completed = STEPS
    for _ in range(PREP):
        if sw.update(y, sw.L0, test_rng, False) is None:
            break
        completed += 1
    continued = STEPS
    if name in ("smooth", "alternating", "strong"):
        z = x.copy()
        for level in light[STEPS:]:
            if sw.update(z, level, rng, True) is None:
                break
            continued += 1
    return completed, bins, x, y, continued


def replay(out, workers):
    out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for name in ARMS:
            records = pool.map(expose, [(name, seed) for seed in SEEDS])
            steps, hist, final, prepared, continued = (np.array(x) for x in zip(*records))
            arrays = dict(
                seeds=np.array(SEEDS),
                completed=steps,
                hist=hist,
                final=final,
                prepared=prepared,
                continued=continued,
            )
            print(
                name,
                "complete",
                (steps == STEPS + PREP).sum(),
                "of",
                len(steps),
                "minimum steps",
                steps.min(),
                "continued",
                np.quantile(continued, [0, 0.5, 1]),
                flush=True,
            )
            np.savez_compressed(out / f"{name}.npz", **arrays)
            reference = HERE / "data" / f"{name}.npz"
            if reference.exists():
                with np.load(reference) as d:
                    assert sorted(d.files) == sorted(arrays)
                    for key, x in arrays.items():
                        np.testing.assert_array_equal(d[key], x)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="New directory for all nine paired treatments.")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    replay(args.out, args.workers)
