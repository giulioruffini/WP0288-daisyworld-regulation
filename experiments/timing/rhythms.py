"""Test temperature regulation at different irradiance periods."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from hold import starting_pairs
from switch import L0, TOPT, update, write_csv

PERIODS = (8, 10, 12, 15, 20, 24, 30, 40, 60, 80, 120, 240)
NREAD = 240
if not __debug__:
    raise RuntimeError("Enable assertions for the paired tests.")


def trial(seed, a0, signal):
    a = a0.copy()
    rng = np.random.default_rng([288, seed, 5011])
    readings = []
    for value in signal:
        t = update(a, value, rng, False)
        if t is None:
            break
        readings.append(t)
    return readings


def run(job):
    seed, (cycled, weather, _) = job
    out = []
    for period in PERIODS:
        assert NREAD % period == 0
        x = .12*np.sin(2*np.pi*np.arange(NREAD)/period)
        assert abs(np.sum(x)) < 1e-12
        assert abs(np.mean(x*x) - .12**2/2) < 1e-14
        results = dict(seed=seed, period=period)
        for label, population in (("fixed", None), ("cycled", cycled), ("weather", weather)):
            values = []
            for direction in (1, -1):
                levels = L0*(1 + direction*x)
                v = TOPT*(levels/L0)**.25 if population is None else trial(seed, population, levels)
                if len(v):
                    assert abs(v[0]-TOPT) < 1e-9
                values.extend(v)
            results[label+"_count"] = len(values)
            results[label] = (float(np.sqrt(np.mean((np.array(values)-TOPT)**2)))
                              if len(values) == 2*NREAD else "")
        out.append(results)
    return out


def report(rows):
    assert len(rows) == len(PERIODS)*83
    assert len(set((r["seed"], r["period"]) for r in rows)) == len(rows)
    valid = [r for r in rows if all(int(r[k+"_count"]) == 2*NREAD
                                   for k in ("fixed","cycled","weather"))]
    print("Pairs at a period with incomplete probes:", len(rows)-len(valid))
    if len(valid) != len(rows):
        return
    by_seed = {}
    print("Period  Fixed   Exposed  Weather  Median gain  Better pairs")
    for p in PERIODS:
        group = [r for r in valid if int(r["period"]) == p]
        assert len(group) == 83
        for r in group:
            by_seed.setdefault(int(r["seed"]), {})[p] = float(r["cycled"]), float(r["weather"])
        fixed, cycled, weather = np.array([[float(r[k]) for k in ("fixed","cycled","weather")]
                                            for r in group]).T
        print(f"{p:5d} {np.median(fixed):7.3f} {np.median(cycled):8.3f} {np.median(weather):8.3f} "
              f"{np.median(weather-cycled):10.3f} {np.sum(cycled<weather):8d}")
    assert len(by_seed) == 83 and all(set(x)==set(PERIODS) for x in by_seed.values())
    def win(d,p):
        return d[p][1]-d[p][0]
    print("At period 30, lower absolute error than at 24 and 40:",
          sum(d[30][0] < min(d[24][0],d[40][0]) for d in by_seed.values()))
    print("At period 30, greater paired gain than at 24 and 40:",
          sum(win(d,30)>max(win(d,24),win(d,40)) for d in by_seed.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        if args.file.exists():
            raise FileExistsError(args.file)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for result in pool.map(run, starting_pairs().items()) for r in result]
        write_csv(args.file, rows)
    with args.file.open() as f:
        report(list(csv.DictReader(f)))


if __name__ == "__main__":
    main()
