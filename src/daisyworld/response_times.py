"""Record temperature error at each reading after a change in irradiance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from rechallenge import jobs, match_mean
from switch import HERE, LENGTH, L0, OPT, PERIOD, S, SIG, TOPT, snapshot, update, write_csv


def response(population, seed, history, condition, change, mutate):
    """First passage toward the albedo that restores the growth optimum."""
    light = L0*(1+change)
    goal = 1-(1-OPT)/(1+change)
    assert abs(population.mean()-OPT) < 1e-12
    assert abs((S*light*(1-goal)/SIG)**.25 - TOPT) < 1e-10
    assert PERIOD == 30
    a = population.copy()
    # Use the same draws for both directions and all conditions of this population.
    rng = np.random.default_rng([288, seed, int(history=="late"), 1216])
    row = dict(seed=seed, history=history, condition=condition, change=change,
               t50=None, t63=None, t80=None, at30=False)
    for t in range(1, 601):
        if update(a, light, rng, mutate) is None:
            raise RuntimeError(f"Reproduction stopped in {row}")
        fraction = (a.mean()-OPT)/(goal-OPT)
        for key, threshold in (("t50", .50), ("t63", .63), ("t80", .80)):
            if row[key] is None and fraction >= threshold:
                row[key] = t
        if t == PERIOD:
            row["at30"] = fraction >= .63
        if t >= PERIOD and row["t80"] is not None:
            return row
    raise RuntimeError(f"Incomplete response in {row}")


def compare(pair):
    (seed, history, a, _, expected), reference = pair
    rng = np.random.default_rng([288, seed, 202])
    rows = []
    for t in range(1, LENGTH+1):
        if update(a, L0, rng, True) is None:
            raise RuntimeError("Loss before the change of light")
        if t not in (3, LENGTH):
            continue
        if t == LENGTH:
            measured = snapshot(a, t)
            for k, v in expected["constant"].items():
                assert abs(measured[k]-v) < 1e-12
        x, _ = match_mean(a)
        measured = snapshot(x, t)
        assert measured["split" if t == 3 else "returned"]
        for k in ("mean", "sd", "score", "central", "dark", "light"):
            assert abs(measured[k]-float(reference[t][k])) < 1e-12
        if t == 3:
            label = x >= .5
            fixed = np.where(label, x[label].mean(), x[~label].mean())
            assert np.unique(fixed).size == 2
            conditions = (("split", x, True), ("two_fixed", fixed, False))
        else:
            conditions = (("gray", x, True), ("gray_fixed", x, False))
        for change in (-.12, .12):
            for name, population, mutate in conditions:
                rows.append(response(population, seed, history, name, change, mutate))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=HERE/"data/gray")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    references = {}
    with (args.data/"rechallenge.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] == "constant" and r["matched"] == "1":
                key = (int(r["seed"]), r["history"])
                references.setdefault(key, {})[int(r["generation"])] = r
    with ProcessPoolExecutor(args.workers) as pool:
        paired = ((job, references[job[:2]]) for job in jobs(args.data))
        rows = [r for result in pool.map(compare, paired) for r in result]
    assert len(rows) == 108*8
    write_csv(args.out, rows)
    for name in ("split", "gray", "two_fixed", "gray_fixed"):
        for change in (-.12, .12):
            times = [r["t63"] for r in rows if r["condition"] == name and r["change"] == change]
            print(name, change, len(times), "first crossing of 63% in updates", min(times), max(times))


if __name__ == "__main__":
    main()
