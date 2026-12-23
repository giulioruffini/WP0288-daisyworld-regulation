"""Separate a reduction in the number of adults from the area their shades control.

Starting from each of 40 archived planets with thermal communication, keep the
same surviving adults at each prescribed population size. They either cover the
whole planet or share it with permanently bare ground. See Supplement S1.4.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import cohorts as archive
from tables import check_csv_bytes
import feedback_history as history
from cover_test import GRAY, LEVELS, N, T0, rms, temperature


def follow(shades, cover, ground, rng):
    """Evolve exactly the occupied fraction for five cycles, counting every missed update."""
    n = len(shades)
    x = shades.copy()
    readings = []
    missed = []
    assert n % 10 == 0 and 0 < cover <= 1
    for j, light in enumerate(np.tile(LEVELS, 5), 1):
        albedo = cover * x.mean() + (1 - cover) * ground
        temp = temperature(albedo, light)
        readings.append(temp)
        weights = np.maximum(0., 1 - .003265 * (temp + 20 * (albedo - x) - T0)**2)
        total = weights.sum()
        if total < 1e-9:
            assert total == 0.  # The numerical guard never excludes an eligible adult here.
            # The first missed update fails the strict test. Freeze births and
            # deaths for these continuations only, so the temperature record
            # can still be compared over the same five cycles in every case.
            missed.append(j)
            continue
        vacancies = rng.choice(n, n // 10, replace=False)
        parents = rng.choice(n, n // 10, p=weights / total)
        x[vacancies] = np.clip(x[parents] + rng.normal(0., .008, n // 10), 0., 1.)
    error = rms(readings)
    return dict(rms_K=np.nan if missed else error, missed=len(missed),
                first_missed=missed[0] if missed else 0, rms_with_pauses_K=error)


def family(record):
    seed = record["seed"]
    initial, _ = history.recover(record)
    rows = []
    for n in (8000, 6000, 4000, 2000, 800):
        keep = None
        for condition, cover, ground in (("whole", 1., GRAY),
                                         ("gray", n / N, GRAY),
                                         ("dark", n / N, .5)):
            if n == N and condition != "whole":
                continue  # The unthinned reference is common to all comparisons.
            # Reset within a comparison. The removed sites and all initial
            # random draws agree. Pauses can make later streams diverge.
            rng = np.random.default_rng([288, seed, 71010])
            mask = np.ones(N, dtype=bool)
            mask[rng.choice(N, N - n, replace=False)] = False
            if condition == "whole":
                keep = mask
            assert np.array_equal(keep, mask) and mask.sum() == n
            row = dict(seed=seed, adults=n, condition=condition, cover=cover,
                       ground=ground if cover < 1 else np.nan)
            row.update(follow(initial[mask], cover, ground, rng))
            rows.append(row)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--write", action="store_true", help="Create a new CSV without replacing one")
    args = parser.parse_args()
    archive.args = args
    source = archive.experiment("temperature/data/histories.csv")
    cases = source[source.series.eq("sine") & source.signal.eq("closed")]
    cases = cases.sort_values("seed").head(40)
    assert cases.seed.tolist() == list(range(12001, 12041)) and cases.strict.eq(1).all()
    with TemporaryDirectory() as work:
        (Path(work) / "switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
        with ProcessPoolExecutor(args.workers, initializer=history.setup, initargs=(work,)) as pool:
            rows = [r for result in pool.map(family, cases.to_dict("records")) for r in result]
    trials = pd.DataFrame(rows)
    assert len(trials) == 40 * (1 + 4 * 3)
    print(trials.groupby(["adults", "condition"]).agg(
        median_K=("rms_K", "median"), interrupted=("missed", lambda a: a.gt(0).sum()),
        first=("first_missed", "min"), last=("first_missed", "max")))
    for ground in (GRAY, .5):
        print("Bare ground", ground, "RMS error in K", rms(temperature(ground, LEVELS)))
    raw = trials.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    file = args.out / "surface_area.csv"
    if args.write:
        args.out.mkdir(exist_ok=True, parents=True)
        with file.open("xb") as stream:
            stream.write(raw)
    check_csv_bytes(file, raw)
    print(file.name, len(rows), sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
