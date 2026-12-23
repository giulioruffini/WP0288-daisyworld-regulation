"""Reproduce the two amplitudes in Table 4B from 100 matched sets of three histories.

The three populations in a set share initial shades, vacancies, uniform draws
for parent choice and mutations. Each phase test restores both interactions,
suspends mutation and records interruptions for 60 updates. The strict test
covers the first 30. A second, separate test uses two sustained light steps.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

N, D, MUT = 8000, 800, .008
Q, K, TOPT, S, SIG, L0 = 20., .003265, 295.5, 917., 5.67e-8, 1.26
GRAY = 1 - SIG * TOPT**4 / (S * L0)
ARMS = ("both", "no competition", "no communication")
COLUMNS = ("amplitude seed arm phase first_miss longest_gap rms hot E0 E2 "
           "mean sd peaks paused barren evolved").split()


def temperature(albedo, light):
    return (S * light * (1 - albedo) / SIG)**.25


def weights(x, light, on=True):
    """The physical temperature always uses actual albedo, even with feedback off."""
    mean = x.mean()
    planet = temperature(mean, light)
    t, reference = (planet, mean) if on else (temperature(GRAY, light), GRAY)
    return planet, np.maximum(0., 1 - K * (t + Q * (reference - x) - TOPT)**2)


def fill(x, w, u):
    c = np.cumsum(w)
    return x[np.searchsorted(c / c[-1], u, side="right").clip(max=N-1)]


def peaks(x):
    """An auxiliary 40-bin diagnostic. The paper's peak criterion is in switch.py."""
    h = np.histogram(x, 40, (0, 1))[0] / N
    h = np.convolve(np.pad(h, 1), [.25, .5, .25], "valid")
    h = np.pad(h, 1)
    top = [i for i in range(1, 41) if h[i] > h[i-1] and h[i] >= h[i+1] and h[i] > .005]
    keep = []
    for i in top:
        if keep and h[keep[-1]:i+1].min() > .5 * min(h[keep[-1]], h[i]):
            if h[i] > h[keep[-1]]:
                keep[-1] = i
        else:
            keep.append(i)
    return len(keep)


def evolve(amp, seed, arm):
    """Return all last-cycle states, gaps under the applied rule and physical exposure."""
    rng = np.random.default_rng([288, seed, 71020])
    x = np.full(N, GRAY)
    saved, err = {}, []
    paused = barren = gap = longest = 0
    for t in range(1380):
        lost = rng.choice(N, D, replace=False)
        u = rng.random(D)
        z = rng.normal(0., MUT, D)
        light = L0 + amp * min(1., t / 840) * np.sin(2 * np.pi * t / 30)
        planet, w = weights(x, light, arm != "no communication")
        if t >= 840:
            err.append(planet - TOPT)
        barren += weights(x, light)[1].sum() < 1e-9
        waiting = arm != "no competition" and w.sum() < 1e-9
        gap = gap + 1 if waiting else 0
        longest = max(longest, gap)
        if arm == "no competition":
            x[lost] = np.clip(x[lost] + z, 0, 1)
        elif waiting:
            paused += 1
        else:
            x[lost] = np.clip(fill(x, w, u) + z, 0, 1)
        if t >= 1350:
            saved[(t + 1) % 30] = x.copy()
    return saved, paused, barren, np.sqrt(np.mean(np.square(err))), longest


def cycle(amp, seed, phase, initial):
    rng = np.random.default_rng([288, seed, phase, 71021])
    y = initial.copy()
    gap = longest = 0
    first = -1
    errors = []
    for j in range(60):
        lost = rng.choice(N, D, replace=False)
        u = rng.random(D)
        light = L0 + amp * np.sin(2 * np.pi * (phase + j) / 30)
        planet, w = weights(y, light)
        if j < 30:
            errors.append(planet - TOPT)
        if w.sum() < 1e-9:
            gap += 1
            longest = max(longest, gap)
            if first < 0:
                first = j
        else:
            gap = 0
            y[lost] = fill(y, w, u)
    return first, longest, np.sqrt(np.mean(np.square(errors))), bool(first == 0 and errors[0] > 0)


def steps(seed, phase, initial):
    rng = np.random.default_rng([288, seed, phase, 71022])
    q = L0 * temperature(GRAY, L0)**4 / temperature(initial.mean(), L0)**4
    error = np.zeros(3)
    lost = [rng.choice(N, D, replace=False) for _ in range(2)]
    draws = [rng.random(D) for _ in range(2)]
    for factor in (.88, 1.12):
        y = initial.copy()
        for k in range(3):
            planet, w = weights(y, q * factor)
            error[k] += (planet - TOPT)**2 / 2
            if k < 2 and w.sum() >= 1e-9:
                y[lost[k]] = fill(y, w, draws[k])
    return np.sqrt(error[[0, 2]])


def one(job):
    amp, seed = job
    out = []
    for arm in ARMS:
        saved, paused, barren, evolved, _ = evolve(amp, seed, arm)
        for phase, a in saved.items():
            out.append((amp, seed, arm, phase, *cycle(amp, seed, phase, a),
                        *steps(seed, phase, a), a.mean(), a.std(), peaks(a),
                        paused, barren, evolved))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("amplitude", type=float, choices=(.36, .63))
    parser.add_argument("workers", type=int, nargs="?", default=4)
    parser.add_argument("sets", type=int, nargs="?", default=100)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"failure_{args.amplitude}.csv.gz"
    if target.exists():
        raise FileExistsError(target)
    jobs = [(args.amplitude, s) for s in range(1, args.sets + 1)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for result in pool.map(one, jobs) for r in result]
    trials = pd.DataFrame(rows, columns=COLUMNS)
    trials.to_csv(target, mode="x", index=False, compression={"method": "gzip", "mtime": 0})
    strict = trials.first_miss.between(0, 29)
    lenient = trials.longest_gap.gt(10)
    print(trials.assign(strict=strict, lenient=lenient).groupby("arm")[["strict", "lenient"]].sum())
