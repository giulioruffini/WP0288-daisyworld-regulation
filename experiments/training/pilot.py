"""Reproduce the preliminary duration comparison. Keep stopped runs in the table."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np
from simulate import PILOT_ARMS, EXPLORATORY, HERE, LIMIT, PREP, irradiance, sw


def describe(name, seed, steps, x):
    return dict(
        history=name,
        seed=seed,
        exposure_updates=min(steps, LIMIT),
        preparation_updates=max(0, steps - LIMIT),
        end_sha256=sha256(x.astype("<f8").tobytes()).hexdigest(),
    )


def one(job):
    name, seed = job
    rng = np.random.default_rng([288, 181202, seed])
    x = np.full(sw.N, sw.OPT)
    light = irradiance(name, seed, pilot=True)
    for i, level in enumerate(light):
        if sw.update(x, level, rng, True) is None:
            return describe(name, seed, i, x)
    y = x.copy()
    for i in range(PREP):
        if sw.update(y, sw.L0, rng, False) is None:
            return describe(name, seed, LIMIT + i, x)
    return describe(name, seed, LIMIT + PREP, x)


def verify(rows):
    for name in PILOT_ARMS:
        obs = [r for r in rows if r["history"] == name]
        assert [int(r["seed"]) for r in obs] == list(EXPLORATORY)
        times = np.array([int(r["exposure_updates"]) for r in obs])
        if name == "alternating":
            assert (times.min(), times.max()) == (2379, 2739)
        else:
            assert (times == LIMIT).all() and all(
                int(r["preparation_updates"]) == PREP for r in obs
            )
        print(name, "completed exposure:", int((times == LIMIT).sum()), "of", len(obs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, help="Repeat the pilot and save a new CSV")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with (HERE / "data" / "pilot.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    verify(rows)
    if args.replay:
        with ProcessPoolExecutor(args.workers) as pool:
            checked = list(
                pool.map(one, [(arm, seed) for arm in PILOT_ARMS for seed in EXPLORATORY])
            )
        verify(checked)
        with args.replay.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=checked[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(checked)
        with args.replay.open(newline="") as stream:
            assert list(csv.DictReader(stream)) == rows
