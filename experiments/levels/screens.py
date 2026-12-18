"""Replay the shared two-level settings of the earlier exploratory searches."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from durations import independent_counts
from excursions import OLD, STEPS, LAST, RISE, search, sw


def run(entry):
    number, row = entry
    assert row.levels == 2 and row.ratio == 1.6
    m, h = int(row.ramp), int(row.hold)
    key = [2026, 1217, 7, 2, m, h, 1600, int(row.seed)]
    if number == 2:
        key.append(20)
    rng = np.random.default_rng(key)
    phase, visit = search.sequence(2, h, m, rng)
    a = np.full(sw.N, sw.OPT)
    hist = np.empty((LAST, 40), np.uint16)
    records = []
    skipped = 0
    for t, p in enumerate(phase):
        light = sw.L0 * 1.6**(p * min(1., t / RISE))
        if t >= STEPS - LAST:
            hist[t + LAST - STEPS] = np.histogram(a, 40, (0., 1.))[0]
            if t + 1 < STEPS and visit[t] >= 0 and visit[t + 1] < 0:
                records.append((visit[t], a.mean()))
        if sw.update(a, light, rng, True) is None:
            skipped += 1
    counts = independent_counts(hist)
    assert np.bincount(counts).argmax() == row.usual
    assert np.mean(counts == 2) == row.exact
    assert skipped / STEPS == row.skipped
    half = len(records) // 2
    fit = np.array([np.mean([a for i, a in records[:half] if i == k]) for k in (0, 1)])
    assert np.mean([np.argmin(abs(fit - a)) == i for i, a in records[half:]]) == row.reading
    return 1


def overlap():
    first = pd.read_csv(OLD / "screen.csv", float_precision="round_trip")
    second = pd.read_csv(OLD / "screen2.csv", float_precision="round_trip")
    first["q"] = 20.
    first["total"] = first.ratio ** (first.levels - 1)
    assert len(first) == 27 * 8 * 4 and len(second) == 32 * 8 * 4
    cols = ["levels", "ramp", "hold", "q", "ratio", "seed"]
    pair = first.merge(second, on=cols, validate="one_to_one")
    assert len(pair) == 32 and (pair.total_x == pair.total_y).all()
    assert (pair.usual_x == pair.usual_y).all() and (pair.skipped_x != pair.skipped_y).any()
    from types import SimpleNamespace
    return [(number, SimpleNamespace(**row)) for number, a in enumerate((first, second), 1)
            for row in a.merge(pair[cols], on=cols).to_dict("records")]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    jobs = overlap()
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        print(sum(pool.map(run, jobs)), "earlier trajectories reproduced")
