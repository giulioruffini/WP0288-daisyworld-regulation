"""Test the effect of temporal correlation at fixed probabilities of the light levels.

The first missed replacement ends exposure under the main rule. Continue past
that point only for a separate, explicitly marked treatment with pauses.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from simulate import sw, SEEDS, LIMIT, RISE, PREP, STEPS, AMP, HERE, irradiance
from analysis import match_mean, moments, response, EDGES

LOW = 0.03 * np.sqrt(2)
# Each nonzero sine value occurs twice in the 30 samples, as does zero.
LEVELS = np.sin(np.arange(-7, 8) * 2 * np.pi / 30)
SOURCES = (
    (AMP, 0),
    (AMP, 0.9),
    (AMP, -0.9),
    (AMP, None),
    (AMP, 0.5),
    (AMP, -0.5),
    (LOW, 0),
    (LOW, 0.9),
    (LOW, -0.9),
)
FOLLOW_UP = tuple((amp, rho) for amp in (0.18, 0.20, 0.22) for rho in (0, 0.9, -0.9))
ALL = SOURCES + FOLLOW_UP


def entropy(count):
    p = np.asarray(count, dtype=float)
    p = p[p > 0] / p.sum()
    return float(-p @ np.log2(p))


def rate(rho):
    """Entropy per update of the level index at constant amplitude."""
    p = np.full(15, (1 - abs(rho)) / 15)
    p[0] += abs(rho)
    return entropy(p)


def source(amp, rho, seed):
    if rho is None:
        assert amp == AMP
        rng = np.random.default_rng([288, 181205, seed])
        light = irradiance("smooth", seed).reshape(-1, 30)
        levels = np.array([rng.permutation(row) for row in light])
        np.testing.assert_array_equal(np.sort(light), np.sort(levels))
        return levels.ravel()
    rng = np.random.default_rng([288, 181204, seed])
    independent = rng.integers(0, 15, size=LIMIT)
    t = np.arange(LIMIT)
    refresh = rng.random(LIMIT) >= abs(rho)
    # Begin in the uniform stationary distribution. Reuse the latest fresh draw.
    last = np.maximum.accumulate(np.where(refresh, t, 0))
    u = LEVELS[independent[last]]
    if rho < 0:
        u[1::2] *= -1
    return sw.L0 * (1 + amp * np.minimum(1.0, t / RISE) * u)


def describe(row, x, prefix):
    h = np.histogram(x, EDGES)[0]
    row[prefix + "_entropy"] = entropy(h)
    row[prefix + "_counts"] = " ".join(map(str, h))
    row[prefix + "_digest"] = sha256(x.astype("<f8").tobytes()).hexdigest()
    stats = moments(x)
    for k in ("mean", "sd", "chi", "bias"):
        row[prefix + "_" + k] = stats[k]
    row[prefix + "_shift"] = (response(x, [1.0])[0] - response(x, [-1.0])[0]) / 2


def expose(job):
    amp, rho, seed = job
    light = source(amp, rho, seed)
    full = light[RISE:STEPS] / sw.L0 - 1
    bins = np.floor(full / 0.025 + 0.5).astype(int)
    row = dict(
        amplitude=amp,
        rho=rho if rho is not None else "shuffle",
        seed=seed,
        light_entropy=entropy(np.unique(bins, return_counts=True)[1]),
        sample_lag=np.corrcoef(full[1:], full[:-1])[0, 1],
        rms_light=np.sqrt(np.mean(full**2)),
        first_miss="",
        skipped=0,
    )
    rng = np.random.default_rng([288, 181202, seed])
    x = np.full(sw.N, sw.OPT)
    errors = []
    for t, level in enumerate(light[:STEPS]):
        T = sw.update(x, level, rng, True)
        if T is None:
            if row["skipped"] == 0:
                row["first_miss"] = t  # Number of completed updates before the first miss.
            row["skipped"] += 1
            T = (sw.S * level * (1 - x.mean()) / sw.SIG) ** 0.25
        if t >= RISE:
            errors.append(T - sw.TOPT)
    row["rms_T"] = np.sqrt(np.mean(np.square(errors)))
    describe(row, x, "end")
    y = x.copy()
    prep_rng = np.random.default_rng([288, 181203, seed])
    for _ in range(PREP):
        if sw.update(y, sw.L0, prep_rng, False) is None:
            raise ValueError(f"No parent during preparation in {job}")
    describe(row, y, "original")
    z, c = match_mean(y)
    row["factor"] = c
    describe(row, z, "matched")
    # Repeat the pilot continuation only in the nine original conditions.
    row["completed_until"] = min(STEPS, row["first_miss"]) if row["skipped"] else STEPS
    if (amp, rho) in SOURCES and not row["skipped"]:
        for level in light[STEPS:]:
            if sw.update(x, level, rng, True) is None:
                break
            row["completed_until"] += 1
    return row


def replay(out, workers):
    with ProcessPoolExecutor(workers) as pool, out.open("x", newline="") as stream:
        writer = None
        for amp, rho in ALL:
            group = list(pool.map(expose, [(amp, rho, seed) for seed in SEEDS]))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=group[0].keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerows(group)
            stream.flush()
            print(
                amp,
                rho,
                "uninterrupted",
                sum(q["skipped"] == 0 for q in group),
                "medians for entropy, slope, error and pauses",
                *(
                    round(float(np.median([q[k] for q in group])), 7)
                    for k in ("matched_entropy", "matched_chi", "rms_T", "skipped")
                ),
                flush=True,
            )
    ref = HERE / "data" / "sources.csv"
    if ref.is_file() and out.resolve() != ref.resolve():
        assert out.read_bytes() == ref.read_bytes()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    replay(args.out, args.workers)
