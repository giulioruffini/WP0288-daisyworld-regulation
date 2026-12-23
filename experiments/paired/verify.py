"""Independent check of the stored trials and the initial response at equal albedo."""
from collections import defaultdict
import csv
import gzip
import math
from pathlib import Path
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "src/daisyworld/data"
T0, L0, q, k = 295.5, 1.26, 20., .003265
n, vacancies = 8000, 800
A0 = 1 - 5.67e-8*T0**4/(917*L0)
assert __debug__, "Run the checks without -O."


def step(population, light, rng, mutate):
    """Equations 7 and 8. The archive consumes a noise draw even for exact inheritance."""
    albedo = population.mean()
    T = (917.*light*(1-albedo)/5.67e-8)**.25
    deviations = T + q*(albedo-population) - T0
    weights = (1-k*deviations**2).clip(min=0.)
    assert weights.sum() >= 1e-9
    vacant = rng.choice(n, vacancies, replace=False)
    parents = rng.choice(n, vacancies, p=weights/weights.sum())
    z = rng.normal(0., .008, vacancies)
    children = population[parents]
    population[vacant] = np.clip(children+z, 0., 1.) if mutate else children
    return T


def moments(a):
    assert abs(a.mean()-A0) < 1.e-12
    x = a-a.mean()
    v, m3 = (x*x).mean(), (x**3).mean()
    denom = 1-k*q*q*v
    offset = -(vacancies/n)*k*q*q*m3/denom
    slope = (vacancies/n)*2*k*q*v/denom

    def change(delta):
        weights = 1-k*(delta-q*x)**2
        assert min(weights) > 0
        return (vacancies/n)*np.average(x, weights=weights)

    h = .0001
    assert abs(change(0.)-offset) < 1e-12
    assert abs((change(h)-change(-h))/(2*h)-slope) < 1e-10
    conversion = T0/(4*(1-A0))
    return v**.5, conversion*slope, -conversion*offset


def check():
    with (DATA/"founders.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["founder"] == "identical"]
    seeds = {int(r["seed"]) for r in rows if r["arm"] == "gradual" and r["complete"] == "1"}
    assert len(seeds) == 83
    assert sum(r["arm"] == "gradual" and r["complete"] == "0" for r in rows) == 17
    assert sum(r["arm"] == "weather" and r["complete"] == "1" for r in rows) == 100
    with gzip.open(HERE/"data/trials.csv.gz", "rt") as f:
        trials = {(int(r["seed"]), r["history"], int(r["matched"]), int(r["draw"]), r["probe"]): r
                  for r in csv.DictReader(f)}
    with (HERE/"data/seeds.csv").open() as f:
        lookup = {(int(r["seed"]), int(r["matched"]), r["probe"]): r for r in csv.DictReader(f)}
    assert len(trials) == 83*2*2*16*3 and len(lookup) == 83*2*4
    stats, prep, matched_first = defaultdict(list), defaultdict(list), {}
    with np.load(DATA/"founders.npz") as archived:
        for seed in sorted(seeds):
            draws = np.random.default_rng([288, seed, 4711]).uniform(.08, .16, 16)
            for history in ("gradual", "weather"):
                original = archived[f"identical_{history}_{seed}_population"].copy()
                rng = np.random.default_rng([288, seed, 202])
                for _ in range(3):
                    step(original, L0, rng, True)
                a = original.mean()
                adjusted = (original*(A0/a) if a > A0 else 1-(1-original)*((1-A0)/(1-a)))
                prep[history].append(moments(adjusted))
                for matched, start in enumerate((original, adjusted)):
                    errs = defaultdict(list)
                    for j, magnitude in enumerate(draws):
                        for probe, delta in (("bright", magnitude), ("dim", -magnitude), ("steady", 0.)):
                            r = trials.pop((seed, history, matched, j, probe))
                            assert abs(float(r["change"])-delta) < 1e-12 and int(r["completed"]) == 10
                            assert abs(float(r["mean"])-start.mean()) < 1e-12 and abs(float(r["sd"])-start.std()) < 1e-12
                            y = start.copy()
                            demographic = np.random.default_rng([288, seed, 4712, j])
                            T = [step(y, L0*(1+delta), demographic, False) for _ in range(10)]
                            assert abs(T[0]-float(r["first"])) < 1e-10 and abs(T[9]-float(r["tenth"])) < 1e-10
                            if matched:
                                pair = (seed, j, probe)
                                if history == "gradual":
                                    matched_first[pair] = T[0]
                                else:
                                    assert abs(T[0]-matched_first.pop(pair)) < 1e-10
                            errs[probe].append((T[9]-T0)**2)
                    errs["changed"] = errs["dim"] + errs["bright"]
                    for group, values in errs.items():
                        rms = math.sqrt(statistics.fmean(values))
                        recorded = float(lookup[seed, matched, group][history+"_rms"])
                        assert math.isclose(rms, recorded, rel_tol=1.e-12)
                        stats[matched, group, history].append(rms)
    assert not trials and not matched_first
    for history, xs in prep.items():
        print(history, "SD, local gain and one-step drift (linearized kelvin)")
        print(np.quantile(xs, [0., .5, 1.], axis=0).round(6))
    for m in (1, 0):
        for p in ("changed", "dim", "bright", "steady"):
            a, b = [np.array(stats[m, p, h]) for h in ("gradual","weather")]
            print("matched" if m else "unaltered", p, "median RMS errors (K), pair counts",
                  round(np.median(a), 5), round(np.median(b), 5), sum(a < b), sum(a > b))
    print("Every first and tenth reading and all seed summaries agree.")


if __name__ == "__main__":
    check()
