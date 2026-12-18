"""Recheck interruptions under the original stopping rule, then repeat on fresh draws."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import numpy as np
import pandas as pd

from sources import source
from simulate import sw, HERE, STEPS, SEEDS

FRESH = tuple(range(23001, 23097))
AMPS = (0.20, 0.22, 0.24)
CORR = (0.9, 0, -0.9)


def count_uninterrupted(job):
    amp, rho, seed = job
    series = source(amp, rho, seed)[:STEPS]
    if rho < 0:
        opposite = source(amp, -rho, seed)[:STEPS]
        np.testing.assert_allclose(
            np.abs(series - sw.L0), np.abs(opposite - sw.L0), atol=1e-14, rtol=0.0
        )
    rng = np.random.default_rng([288, 181202, seed])
    a = np.full(sw.N, sw.OPT)
    for i, level in enumerate(series):
        if sw.update(a, level, rng, True) is None:
            return seed, amp, rho, i
    return seed, amp, rho, STEPS


def verify(table):
    pilot = pd.read_csv(HERE / "data" / "sources.csv", dtype={"rho": str})
    data = pd.read_csv(table)
    assert len(data) == len(AMPS) * len(CORR) * (len(SEEDS) + len(FRESH))
    for amp in AMPS:
        for rho in CORR:
            old = pilot[np.isclose(pilot.amplitude, amp) & (pilot.rho == str(rho))]
            new = data[np.isclose(data.amplitude, amp) & np.isclose(data.rho, rho)]
            assert list(new.seed) == list(SEEDS + FRESH)
            assert list(old.seed) == list(SEEDS)
            np.testing.assert_array_equal(
                new.completed.values[: len(SEEDS)], np.minimum(STEPS, old.completed_until.values)
            )
            for subset in (new.iloc[: len(SEEDS)], new.iloc[len(SEEDS) :]):
                print(amp, rho, int((subset.completed == STEPS).sum()), "/", len(subset))


def replay(out, workers):
    with out.open("x", newline="") as stream, ProcessPoolExecutor(workers) as pool:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "amplitude", "rho", "completed"])
        for amp in AMPS:
            for rho in CORR:
                rows = list(pool.map(count_uninterrupted, [(amp, rho, s) for s in SEEDS + FRESH]))
                writer.writerows(rows)
                stream.flush()
                print(
                    "Fresh",
                    amp,
                    rho,
                    sum(row[3] == STEPS for row in rows[len(SEEDS) :]),
                    "of",
                    len(FRESH),
                    flush=True,
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    ref = HERE / "data" / "continuity.csv"
    if args.out:
        replay(args.out, args.workers)
        if ref.is_file():
            assert args.out.read_bytes() == ref.read_bytes()
    verify(args.out or ref)
