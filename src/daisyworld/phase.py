"""Reproduce the histograms, founder comparisons and six period cells in Figure 3.
Use --full to replay all 39,600 runs of the period survey. Score after replacement."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from switch import AMP, HERE, K, L0, MUT, OPT, Q, S, SIG, TOPT, distribution, weather

ARCHIVE = HERE / "data" / "phase" / "seasonal_map.npz"
BINS = np.linspace(0, 1, 61)
SEEDS = 40
# Three outcomes at one mutation SD and a cross-section at all three SDs.
CHECKS = ((MUT, .625, 375), (MUT, .625, 35), (MUT, .625, 14),
          (.004, .625, 115), (MUT, .625, 115), (.016, .625, 115))


def histogram(a):
    return np.histogram(a, bins=BINS)[0]


def outside(a, limits):
    return np.count_nonzero((a < limits[0]) | (a > limits[1]))


def start_scores(pool, periods, group):
    tasks = ((int(p), AMP, MUT, i, group) for p in periods for i in range(6))
    scores = list(pool.map(simulate, tasks))
    if None in scores:
        raise ValueError(f"Unexpected reproductive failure in {group} founders")
    return np.array(scores).reshape(len(periods), 6)


def snapshots(samples):
    """Preserve each contemporaneous distribution as well as the pooled counts."""
    return dict(observed=np.stack([histogram(a) for a in samples]),
                scores=np.array([distribution(a)[0] for a in samples]))


def map_frequencies(logp, amplitudes, frequencies, x, y):
    """Bilinear interpolation in log period and amplitude within the sampled range."""
    # Use one set of nonnegative weights for the three frequencies at each point.
    def along_axis(knots, target, values):
        if target.min() < knots[0] or target.max() > knots[-1]:
            raise ValueError("The map cannot extend beyond the observed conditions")
        j = np.searchsorted(knots, target, side="right").clip(1, len(knots)-1)
        w = ((target - knots[j-1]) / (knots[j] - knots[j-1]))[:, None, None]
        return (1-w)*values[j-1] + w*values[j]

    rows = along_axis(logp, x, frequencies.swapaxes(0, 1)).swapaxes(0, 1)
    return along_axis(amplitudes, y, rows)


def load_map(path=ARCHIVE):
    with np.load(path) as z:
        data = dict(z)
    for k in ("split", "failed"):
        assert data[k].shape == (3, 15, 22)
        assert np.issubdtype(data[k].dtype, np.integer) and data[k].min() >= 0
    assert (data["split"] + data["failed"]).max() <= SEEDS
    assert all(np.all(np.diff(data[k]) > 0) for k in ("periods", "amps", "mut"))
    assert all(data[k].shape == (60,) for k in ("slow", "fast", "pooled"))
    assert data["slow"].sum() == data["fast"].sum() == 40000
    assert data["pooled"].sum() == 320000
    assert data["observed"].shape == (8, 60)
    np.testing.assert_array_equal(data["observed"].sum(0), data["pooled"])
    np.testing.assert_array_equal(data["observed"].sum(1), np.full(8, 40000))
    for group in ("gray", "two"):
        assert data[group].shape == (8, 6)
        assert np.all((0 <= data[group]) & (data[group] <= 1))
    return data


def simulate(spec):
    """Repeat the survey with its original draw order and observation times."""
    period, amplitude, sd, seed, start = spec
    pooled = start == "pooled"
    n = 40000 if start in ("histogram", "pooled") else 6000
    rng = np.random.default_rng(seed)
    if start == "two":
        a = np.where(rng.random(n) < .5, .20, .85) + rng.normal(0, .01, n)
    else:
        a = rng.normal(OPT, .02, n)
    a = np.clip(a, 0, 1)
    steps, rise = (32 * period, 14 * period) if pooled else (8000, 3600)
    t = np.arange(steps)
    light = L0 + amplitude * np.minimum(1., t / rise) * np.sin(2 * np.pi * t / period)
    if pooled:
        light *= 1 + weather(rng.normal(0, 1, steps), None)
        first = 20 * period
        sample_times = {first + round(k * period / 8) for k in range(8)}
        samples = []
    scores = []
    for g, level in enumerate(light):
        if pooled and g in sample_times:
            samples.append(a.copy())
        A = a.mean()
        temp = (S * level * (1 - A) / SIG) ** .25
        w = np.maximum(0., 1 - K * (temp + Q * (A - a) - TOPT) ** 2)
        if w.sum() < 1e-9:
            return None
        die = rng.choice(n, n // 10, replace=False)
        parents = rng.choice(n, n // 10, p=w / w.sum())
        a[die] = np.clip(a[parents] + rng.normal(0, sd, n // 10), 0, 1)
        if start in ("gray", "two") and g > steps - 4 * period:
            scores.append(distribution(a)[0])
    if pooled:
        shades = np.concatenate(samples)
        optimum = np.clip(1 - TOPT**4 * SIG / (S * light[first:]), 0, 1)
        limits = np.array([optimum.min(), optimum.max()])
        return histogram(shades), limits, outside(shades, limits), snapshots(samples)
    if start == "histogram":
        return histogram(a)
    return float(np.mean(scores))


def cell_index(data, key):
    return tuple(np.flatnonzero(data[k] == v).item() for k, v in zip(("mut", "amps", "periods"), key))


def replay(data, pool, full):
    jobs = [(60, AMP, MUT, 3, "pooled"), (4000, AMP, MUT, 1, "histogram"),
            (40, AMP, MUT, 1, "histogram")]
    (pooled, limits, tail, frames), slow, fast = pool.map(simulate, jobs)
    for key in frames:
        np.testing.assert_array_equal(frames[key], data[key])
    for k, actual in (("slow", slow), ("fast", fast), ("pooled", pooled),
                      ("limits", limits), ("outside", tail)):
        np.testing.assert_array_equal(actual, data[k])
    print("Three histograms, eight snapshots and scores, reference limits and tail count match.", flush=True)
    for group in ("gray", "two"):
        actual = start_scores(pool, data["pers"], group)
        np.testing.assert_array_equal(actual, data[group])
        print(f"All 48 scores match for {group} founders.", flush=True)
    checks = CHECKS
    if full:
        checks = [(s, a, p) for s in data["mut"] for a in data["amps"] for p in data["periods"]]
    for key in checks:
        sd, amplitude, period = key
        index = cell_index(data, key)
        tasks = ((int(period), float(amplitude), float(sd), i, "gray") for i in range(SEEDS))
        scores = list(pool.map(simulate, tasks))
        split = sum(x is not None and x > .35 for x in scores)
        failed = scores.count(None)
        print(f"{sd:.3f} {amplitude:.3f} {period:4d}   split {split}, failed {failed}", flush=True)
        assert (split, failed) == (data["split"][index], data["failed"][index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        replay(load_map(), pool, args.full)


if __name__ == "__main__":
    main()
