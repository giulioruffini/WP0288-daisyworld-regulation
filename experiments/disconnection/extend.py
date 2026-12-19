"""Follow the six one-planet rules. Raw paths go to a temporary directory."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from climate import (
    N,
    KILL,
    MU,
    GRAY,
    P,
    LIGHTS,
    NSEED,
    T,
    TARGET,
    K,
    sense,
    L0,
    RAMP,
    PRE,
)

ORDER = ("model", "own", "linked", "gray", "site", "lottery")
LIFE = N // KILL
DURATION = 4400
NEUTRAL = 44400
BINS = 60


def levels(key, duration=DURATION):
    n = duration * LIFE
    if key in P:
        p = P[key]
        assert n % p == 0
        wave = np.sin(2 * np.pi * np.arange(p) / p)
        return L0 + 0.63 * np.minimum(1.0, np.arange(n) / RAMP) * np.tile(wave, n // p)
    light = np.full(n, L0)
    light[PRE:] *= {"up": 1.12, "down": 0.88, "constant": 1.0}[key]
    return light


def location(folder, rule, key, seed):
    if rule in ORDER[-2:]:
        key = "neutral"
    return folder / f"{rule}_{key}_{seed:02}.npz"


class PathData:
    """The census at time t precedes that replacement, just as the temperature does."""

    def __init__(self, duration):
        self.a = np.full(N, GRAY)
        self.mean = np.empty(duration * LIFE + 1)
        self.missed = np.zeros(duration * LIFE, dtype=bool)
        self.hist = np.empty((duration + 1, BINS), dtype=np.int16)
        self.sd = np.empty(duration + 1)

    def record(self, t):
        a = self.a
        self.mean[t] = a.mean()
        if t % LIFE == 0:
            s = t // LIFE
            self.sd[s] = a.std()
            self.hist[s] = np.bincount(
                np.minimum((a * BINS).astype(int), BINS - 1), minlength=BINS
            )
        return self.mean[t]

    def save(self, path):
        self.record(len(self.mean) - 1)
        with path.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(
                f, mean=self.mean, missed=self.missed, hist=self.hist, sd=self.sd
            )
        path.with_suffix(".partial").replace(path)


def run(folder, key, rule, seed):
    # Both neutral rules use the very same random variates as each selected history.
    neutral = rule == "site"
    targets = [
        location(folder, r, key, seed) for r in (ORDER[-2:] if neutral else (rule,))
    ]
    if all(t.exists() for t in targets):
        return
    duration = NEUTRAL if neutral else DURATION
    rng = np.random.default_rng([290, 1219, seed])
    path = PathData(duration)
    a = path.a
    if neutral:
        other = PathData(duration)
        b = other.a
    else:
        light = levels(key, duration)
    for t in range(duration * LIFE):
        A = path.record(t)
        vacant = rng.choice(N, KILL, replace=False)
        draws = rng.random(KILL)
        noise = rng.normal(0.0, MU, KILL)
        if neutral:
            other.record(t)
            a[vacant] = np.clip(a[vacant] + noise, 0.0, 1.0)
            parents = (draws * N).astype(int)
            b[vacant] = np.clip(b[parents] + noise, 0.0, 1.0)
            continue
        L = light[t]
        local = sense(rule, A, a, L, T(A, L))
        weights = np.maximum(0.0, 1.0 - K * (local - TARGET) ** 2)
        total = weights.sum()
        if total < 1.0e-9:
            path.missed[t] = True
            continue
        cm = np.cumsum(weights / total)
        parents = np.searchsorted(cm / cm[-1], draws, side="right")
        a[vacant] = np.clip(a[parents] + noise, 0.0, 1.0)
    path.save(targets[0])
    if neutral:
        other.save(targets[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.paths.mkdir(exist_ok=True, parents=True)
    jobs = [("neutral", "site", s) for s in range(NSEED)]
    jobs += [
        (condition, r, s)
        for s in range(NSEED)
        for condition in LIGHTS
        for r in ORDER[:4]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, args.paths, *j) for j in jobs]
        for i, done in enumerate(as_completed(futures), 1):
            done.result()
            if i % 16 == 0:
                print(f"{i} of {len(jobs)} tasks complete", flush=True)


if __name__ == "__main__":
    main()
