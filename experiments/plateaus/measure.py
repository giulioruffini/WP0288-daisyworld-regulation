"""Reduce independent histories, keeping the seed as the unit of replication."""

import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

from step import ARMS, END, LIGHT, SEEDS, STRIDE, UPDATES, WARM, s, temperature

# Each range excludes the earlier boundary and includes the later one.
WINDOWS = [
    (0, 100),
    (100, 200),
    (200, 300),
    (300, 400),
    (400, 600),
    (600, 800),
    (800, 1000),
    (1000, 2000),
    (2000, 3000),
    (3000, 4000),
]
STARTS = ("direct", "grown")


def window(left, right):
    assert not left % STRIDE and not right % STRIDE
    return slice(left // STRIDE + 1, right // STRIDE + 1)


def w1(p, q):
    """First Wasserstein distance on the equally spaced centers of the bins."""
    return np.abs(np.cumsum(p - q, axis=-1)).mean(axis=-1)


def discrepancy(a, b):
    return w1(a.mean(axis=0), b.mean(axis=0))


def split_reference(b, rng, n=500):
    """Two independent sets of histories drawn from the same time interval."""
    assert len(b) % 2 == 0
    idx = np.array([rng.permutation(len(b)) for _ in range(n)])
    first, second = np.split(idx, 2, axis=1)
    return w1(b[first].mean(axis=1), b[second].mean(axis=1))


def series(traces, hist, inputs, arm, n):
    items = [np.load(inputs / f"{arm}_{i:02}.npz") for i in range(n)]
    for key in ["warm"] + [f"{h}_{sign}" for h, sign in product(STARTS, LIGHT)]:
        assert all(record[key + "_complete"] for record in items), (key, arm)
        assert all(
            record[key + "_updates"] == UPDATES * (WARM if key == "warm" else END)
            for record in items
        )
        label = f"{arm}_{key}"
        x = np.stack([record[key + "_trace"] for record in items])
        y = np.stack([record[key + "_counts"] for record in items])
        traces[label] = x
        traces[label + "_early"] = np.stack([record[key + "_early"] for record in items])
        # Exact boundary masses and estimates of the average distribution.
        assert (y.sum(axis=2) == s.N).all()
        hist[label] = y.sum(axis=0, dtype=np.int32)
        w = WINDOWS if key != "warm" else [(0, 400), (400, 800), (800, 1200)]
        hist[label + "_integrated"] = np.stack(
            [y[:, window(a, b)].sum(axis=1, dtype=np.int32) for a, b in w], axis=1
        )
        if key == "warm":
            continue
        if key.startswith("grown"):
            np.testing.assert_array_equal(x[:, 0, :2], traces[arm + "_warm"][:, -1, :2])
    for item in items:
        item.close()


def distributions(hist, label):
    b = hist[label + "_integrated"]
    return b / b.sum(axis=-1, keepdims=True)


def summarize(traces, hist, n=SEEDS):
    rng = np.random.default_rng(20261219)
    rows, stats, dates = [], [], []
    for arm, sign in product(ARMS, LIGHT):
        prefix = arm + "_grown_" + sign
        prior = distributions(hist, prefix)[:, -1]
        control = distributions(hist, arm + "_direct_" + sign)[:, -1]
        ds = discrepancy(prior, control)
        horizon = s.L0 * LIGHT[sign]
        for start in STARTS:
            name = f"{arm}_{start}_{sign}"
            trace = traces[name]
            order = distributions(hist, name)
            previous, last = order[:, -2], order[:, -1]
            noise = split_reference(last, rng)
            meta = dict(arm=arm, sign=sign, start=start)
            end = trace[:, window(3000, 4000)]
            pen = trace[:, window(2000, 3000)]
            delta = end.mean(axis=1) - pen.mean(axis=1)
            rows.append(
                dict(
                    **meta,
                    mean=end[:, :, 0].mean(),
                    sd=end[:, :, 1].mean(),
                    error=end[:, :, 2].mean(),
                    rms=np.sqrt((end[:, :, 2] ** 2).mean()),
                    p0=end[:, :, 3].mean(),
                    p1=end[:, :, 4].mean(),
                    split=end[:, :, 5].mean(),
                    mean_shift=delta[:, 0].mean(),
                    sd_shift=delta[:, 1].mean(),
                    distance_early_late=discrepancy(order[:, 3], last),
                    distance_windows=discrepancy(previous, last),
                    distance_starts=ds,
                    split_half_med=np.median(noise),
                    split_half_95=np.quantile(noise, 0.95),
                )
            )
            for seed in range(n):
                y = traces[name + "_early"][seed]
                err = temperature(y, horizon) - s.TOPT
                halves = np.flatnonzero(abs(err) <= abs(err[0]) / 2)
                dates.append(
                    dict(
                        **meta,
                        seed=seed,
                        initial=err[0],
                        first_half=(halves[0] if len(halves) else np.nan),
                        A400=trace[seed, 400 // STRIDE, 0],
                        sd400=trace[seed, 400 // STRIDE, 1],
                    )
                )
                for i, (l, r) in enumerate(WINDOWS):
                    t = trace[seed, window(l, r)]
                    stats.append(
                        dict(
                            **meta,
                            seed=seed,
                            after=l,
                            through=r,
                            A=t[:, 0].mean(),
                            sd=t[:, 1].mean(),
                            error=t[:, 2].mean(),
                            rms=np.sqrt(np.mean(t[:, 2] ** 2)),
                            at_0=t[:, 3].mean(),
                            at_1=t[:, 4].mean(),
                            split=t[:, 5].mean(),
                            distance_to_early=w1(order[seed, i], order[seed, 3]),
                            distance_to_late=w1(order[seed, i], last[seed]),
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(stats), pd.DataFrame(dates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    t, h = {}, {}
    for arm in ARMS:
        series(t, h, args.inputs, arm, args.seeds)
    np.savez_compressed(args.out / "course.npz", **t)
    np.savez_compressed(args.out / "densities.npz", **h)
    results = summarize(t, h, args.seeds)
    for table, file in zip(results, ("average", "windows", "first")):
        table.to_csv(args.out / (file + ".csv"), index=False)
    print(results[0].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
