"""Separate acquisition on a recorded climate from correction by a living surface."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from step import s, temperature

SEEDS = list(range(7, 107))
UPDATES = np.arange(46 * s.PERIOD)
LIGHT = s.L0 + s.AMP * np.minimum(1.0, UPDATES / (28 * s.PERIOD)) * np.sin(
    2 * np.pi * UPDATES / s.PERIOD
)


def digest(x):
    return sha256(x.astype("<f8").tobytes()).hexdigest()


def groups(a, n):
    # The same trough and abundance thresholds as the multiple-level experiment.
    bins = np.histogram(a, bins=n, range=(0, 1))[0]
    smooth = np.convolve(np.pad(bins, 1, mode="edge"), [1, 2, 1], mode="valid")
    peaks = list(
        np.flatnonzero(
            (smooth > np.r_[-1, smooth[:-1]])
            & (smooth >= np.r_[smooth[1:], -1])
            & (20 * smooth > smooth.max())
        )
    )
    i = 0
    while i + 1 < len(peaks):
        l, r = peaks[i : i + 2]
        if 20 * smooth[l : r + 1].min() > 13 * min(smooth[l], smooth[r]):
            peaks.pop(i + int(smooth[r] <= smooth[l]))
            i = max(0, i - 1)
        else:
            i += 1
    cuts = [l + 1 + int(np.argmin(smooth[l : r + 1])) for l, r in zip(peaks, peaks[1:])]
    return sum(int(v.sum() >= 0.03 * s.N) for v in np.split(bins, cuts))


def grow(seed, rule, record=None):
    rng = np.random.default_rng(seed)
    rng.normal(s.OPT, 0.02, s.N)
    rng.standard_normal(len(LIGHT))
    a = np.full(s.N, s.OPT)
    A = np.empty(len(LIGHT))
    for j, L in enumerate(LIGHT):
        A[j] = a.mean()
        if rule == "shared":
            if s.update(a, L, rng, True) is None:
                raise RuntimeError(f"No parent at {seed}, {rule}, {j}")
            continue
        if rule == "replay":
            ref = record[j]
            local = temperature(ref, L) + s.Q * (ref - a)
        elif rule == "own":
            local = temperature(a, L)
        elif rule == "one_parent":
            local = None
        else:
            raise ValueError(rule)
        lost = rng.choice(s.N, s.D, replace=False)
        draws = rng.random(s.D)
        if local is None:
            parents = lost
        else:
            w = np.maximum(0.0, 1.0 - s.K * (local - s.TOPT) ** 2)
            if w.sum() < 1.0e-9:
                raise RuntimeError(f"No parent at {seed}, {rule}, {j}")
            cum = np.cumsum(w / w.sum())
            parents = np.searchsorted(cum / cum[-1], draws, side="right")
        a[lost] = np.clip(a[parents] + s.MUT * rng.standard_normal(s.D), 0.0, 1.0)
    return a, A


def test(a, seed):
    A = a.mean()
    scale = min(s.OPT / A, (1.0 - s.OPT) / (1.0 - A))
    cases = [
        ("mean", s.OPT + scale * (a - A), s.L0),
        ("light", a, s.L0 * (1.0 - s.OPT) / (1.0 - A)),
    ]
    measures = []
    for name, start, baseline in cases:
        for feedback in (True, False):
            trials = []
            for j, fraction in enumerate((0.88, 1.12)):
                rng = np.random.default_rng([288, 19, 12, 120, seed * 2 + j])
                x = start.copy()
                L = baseline * fraction
                trace = [temperature(x.mean(), L)]
                for _ in range(10):
                    ref = x.mean() if feedback else start.mean()
                    Ti = temperature(ref, L) + s.Q * (ref - x)
                    w = np.maximum(0.0, 1.0 - s.K * (Ti - s.TOPT) ** 2)
                    assert w.sum() > 1.0e-9
                    vac = rng.choice(s.N, s.D, replace=False)
                    cdf = np.cumsum(w)
                    parent = np.searchsorted(cdf / cdf[-1], rng.random(s.D), side="right")
                    x[vac] = x[parent]
                    trace.append(temperature(x.mean(), L))
                trials.append(trace)
            rms = np.mean((np.array(trials) - s.TOPT) ** 2, axis=0) ** 0.5
            vals = {
                f"{kind}{i}": v
                for kind, y in zip(("dim", "bright", "rms"), trials + [rms])
                for i, v in enumerate(y)
            }
            measures.append(dict(match=name, used="shared" if feedback else "held", **vals))
    return measures


def donor(seed):
    a, A = grow(seed, "shared")
    return seed, a, A


def receiver(job):
    (seed, b, trajectory), (source, record) = job
    assert seed != source
    rows = []
    for arm in ("shared", "replay", "own", "one_parent"):
        a, A = (b, trajectory) if arm == "shared" else grow(seed, arm, record)
        error = np.mean((temperature(A[-540:], LIGHT[-540:]) - s.TOPT) ** 2) ** 0.5
        row = dict(
            seed=seed,
            trained=arm,
            source=(source if arm == "replay" else ""),
            shade_hash=digest(a),
            record_hash=digest(A),
            source_hash=digest(record) if arm == "replay" else "",
            training_error=error,
            sd=a.std(),
            **{f"end{n}": groups(a, n) for n in (30, 40, 60)},
        )
        rows.extend(dict(**row, **t) for t in test(a, seed))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        original = list(pool.map(donor, SEEDS))
        records = [(s, A) for s, _, A in original]
        todo = zip(original, records[1:] + records[:1])
        table = pd.DataFrame([row for batch in pool.map(receiver, todo) for row in batch])
    table.to_csv(args.out, index=False, mode="x")
    print(
        table.query('match=="mean"')
        .groupby(["trained", "used"])[["training_error", "end30", "rms0", "rms2", "rms10"]]
        .median()
        .round(4)
    )


if __name__ == "__main__":
    main()
