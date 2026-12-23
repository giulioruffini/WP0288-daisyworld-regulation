"""Independently verify replacement and loss of growth in the Figure S1 histories.

This implementation samples parents by the cumulative distribution and
tracks the ancestors at each site during the tests with exact inheritance.
It does not import the simulator or feedback_history.py.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

import cohorts as archive
from exposure_inputs import Mutations, sine

A0 = 1 - 5.67e-8 * 295.5**4 / (917. * 1.26)
L = 1.26 + .36 * np.minimum(1., np.arange(1380)/840) * sine()


def digest(a):
    return sha256(a.astype("<f8").tobytes()).hexdigest()


def physical(a, light):
    return 295.5 * (light / 1.26 * (1. - a.mean()) / (1. - A0))**.25


def births(weights, rng):
    assert weights.sum() >= 1e-9
    vacant = rng.choice(8000, 800, replace=False)
    cdf = np.cumsum(weights / weights.sum())
    parent = np.searchsorted(cdf / cdf[-1], rng.random(800), side="right")
    return vacant, parent, rng.standard_normal(800)


def can_grow(a, light):
    local = physical(a, light) + 20 * (a.mean() - a)
    return bool((abs(local - 295.5) < 1 / np.sqrt(.003265)).any())


def history(seed, signal, fingerprint, final_cycle=None, observe=None):
    rng = np.random.default_rng(seed)
    rng.standard_normal(8000 + 1380)
    rng = Mutations(rng, seed)
    z = np.full(8000, A0)
    # A phase check distinguishes the state at the end of the last dim
    # half-cycle from the other temperatures reached during that cycle.
    phase = []
    for j, level in enumerate(L):
        if observe is not None:
            observe(j, z)
        if j >= 1350:
            phase.append(can_grow(z, 1.26))
        a = A0 if signal == "separate" else z.mean()
        T = (917. * level * (1. - a) / 5.67e-8)**.25
        patch = T + 20. * ((z.mean() if signal == "closed" else A0) - z)
        v, p, m = births((1 - .003265 * (patch - 295.5)**2).clip(min=0), rng)
        z[v] = (z[p] + .008*m).clip(0, 1)
        if final_cycle is not None and j >= 1350:
            final_cycle.append(z.copy())
    assert digest(z) == fingerprint
    return z, phase


def step(shade, ancestors, level, rng):
    a = shade[ancestors]
    patch = physical(a, level) + 20. * (a.mean() - a)
    weight = (1 - .003265*(patch - 295.5)**2).clip(min=0)
    v, p, _ = births(weight, rng)
    ancestors[v] = ancestors[p]


def verify(job):
    row, tests = job
    seed, signal = row["seed"], row["signal"]
    a, phase = history(seed, signal, row["sha256"])
    assert len(tests) == 3 and {t["test"] for t in tests} == {"common", "mean", "light"}
    measured = 0
    largest = 0.
    for t in tests:
        assert t["evolved_hash"] == row["sha256"]
        start = np.arange(8000)
        base = 1.26
        z = a.copy()
        if t["test"] == "common":
            if signal == "separate":
                assert not can_grow(a, base)
                assert physical(a, base) - 20 > 295.5 + 1/np.sqrt(.003265)
                assert t["prep"] == t["ready"] == 0
                assert all(np.isnan(t[f"{s}{j}"]) for s in ("dim","bright","E") for j in range(10))
                continue
            rng = np.random.default_rng([288, seed, 52088])
            for _ in range(10):
                step(z, start, base, rng)
            assert t["prep"] == 10 and digest(z[start]) == t["initial_hash"]
        elif t["test"] == "mean":
            if a.mean() <= A0:
                z = 1 - (1 - a) * ((1 - A0) / (1 - a.mean()))
            else:
                z = a * (A0 / a.mean())
            assert abs(z.mean() - A0) < 1e-13
        else:
            base = 5.67e-8 * 295.5**4 / (917. * (1 - a.mean()))
            assert digest(z) == t["initial_hash"]
        assert t["ready"] == 1
        assert abs(base - t["base_L"]) < 1.e-10
        assert abs(physical(z[start], base) - t["base_T"]) < 6e-10
        paths = []
        for sign, side in ((-1, "dim"), (1, "bright")):
            level = base * (1 + sign * .12)
            rng = np.random.default_rng([288, seed, 52089])
            idx = start.copy()
            trace = []
            for j in range(10):
                temp = physical(z[idx], level)
                trace.append(temp)
                err = abs(temp - t[f"{side}{j}"])
                assert err <= 6.e-10, (seed, t["test"], side, j, err)
                measured += 1
                largest = max(largest, err)
                if j < 9:
                    step(z, idx, level, rng)
            paths.append(trace)
        rms = np.linalg.norm(np.array(paths) - 295.5, axis=0)/np.sqrt(2)
        np.testing.assert_allclose(rms, [t[f"E{j}"] for j in range(10)], rtol=0, atol=6e-10)
    return measured, largest, signal, phase, seed


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    archive.args = args
    rows = archive.experiment("temperature/data/histories.csv")
    rows = rows.query('series=="sine" and signal in ["separate", "thermal"]')
    tests = pd.read_csv(args.data / "feedback_history.csv")
    assert len(rows) == 200 and len(tests) == 600
    groups = {k: v.to_dict("records") for k,v in tests.groupby(["seed", "signal"])}
    jobs = [(r, groups[(r["seed"], r["signal"])]) for r in rows.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(verify, jobs))
    count = sum(x[0] for x in results)
    assert count == 10000
    print(count, "temperatures checked. Largest absolute difference in K", max(x[1] for x in results))
    saved = pd.read_csv(args.data / "feedback_phases.csv").set_index(["seed","signal"])
    assert len(saved) == 200 and saved.index.is_unique
    for _, _, k, phases, seed in results:
        np.testing.assert_array_equal(saved.loc[(seed, k)].values, phases)
    for k in ("thermal", "separate"):
        phases = np.array([x[3] for x in results if x[2] == k])
        assert phases.shape == (100,30)
        print(k, "populations able to grow at mean light at each phase of the last cycle", phases.sum(0))


if __name__ == "__main__":
    main()
