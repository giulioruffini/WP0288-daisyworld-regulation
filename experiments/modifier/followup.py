"""Independent starts for introductions, and fixed-size references for the original runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np

import competition as c
from study import N, D, PERIOD, AMP, TAIL, p, sw

HERE = Path(__file__).resolve().parent
SIZES = (.002, .004, .008, .016, .032, .04, .064, .128, .16, .2)
FRESH = range(12, 60)


def grid(job):
    size, seed = job
    rng = np.random.default_rng([2026, 1218, 5, PERIOD, int(1000 * AMP), 1, seed])
    a, T = np.full(N, sw.OPT), np.empty(p.STEPS)
    r = dict(size=size, seed=seed)
    for j in range(p.STEPS):
        value = c.step(a, None, j, size, None, "clip", rng)
        if value is None:
            return dict(r, stop=j + 1)
        T[j] = value
        rng.normal(0, 1, D)  # Match the draws used to copy the variable modifier.
    return dict(r, stop=0, error=np.sqrt(np.mean((T[-TAIL:] - p.TOPT) ** 2)), spread=a.std())


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, fields, rows):
    with path.open("x", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields.split(), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def review(fixed, fresh):
    refs = {(r["arm"], int(r["seed"])): r for r in read(HERE / "check.csv")}
    assert len(fixed) == len(SIZES) * len(p.SEEDS)
    print("Fixed size, completed, median error (K), lower error than inherited")
    for size in SIZES:
        part = [r for r in fixed if float(r["size"]) == size]
        assert sorted(int(r["seed"]) for r in part) == list(p.SEEDS)
        done = [r for r in part if not int(r["stop"])]
        if size == .008:
            assert len(done) == len(part)
            for r in done:
                for key in ("error", "spread"):
                    assert abs(float(r[key]) - float(refs["inert", int(r["seed"])][key])) < 1e-12
        errors = [float(r["error"]) for r in done]
        better = sum(float(r["error"]) < float(refs["inherited", int(r["seed"])]["error"]) for r in done)
        print(size, len(done), round(np.median(errors), 4) if done else "-", better)
    assert len(fresh) == len(FRESH) * 2 * len(c.PHASES) * len(c.RULES)
    table = {(r["rule"], r["phase"], int(r["seed"]), r["arm"]): r for r in fresh}
    print("rule phase arm complete lost above_1% both_10% median_error_K")
    for rule in c.RULES:
        for ph in c.PHASES:
            pairs = []
            for s in FRESH:
                pair = [table[rule, ph, s, arm] for arm in ("other", "neutral")]
                for r in pair:
                    assert float(r["resident"]) == c.LARGE
                    if not int(r["stop"]):
                        seq = list(map(int, r["course"].split()))
                        assert len(seq) == 20 and int(r["final"]) == seq[-1]
                        assert 0 <= int(r["least"]) <= seq[-1] <= int(r["most"]) <= N
                if all(not int(r["stop"]) for r in pair):
                    pairs.append(pair)
            for arm in ("other", "neutral"):
                part = [table[rule, ph, s, arm] for s in FRESH if not int(table[rule, ph, s, arm]["stop"])]
                print(rule, ph, arm, len(part), sum(int(r["final"]) == 0 for r in part),
                      sum(int(r["final"]) > c.INTRODUCED for r in part),
                      sum(int(r["least"]) >= .1*N and int(r["most"]) <= .9*N for r in part),
                      round(np.median([float(r["error"]) for r in part]), 3) if part else "-")
            diff = [int(a["final"]) - int(b["final"]) for a, b in pairs]
            cost = [float(a["error"]) - float(b["error"]) for a, b in pairs]
            print("  more / tied / fewer descendants", sum(d > 0 for d in diff), diff.count(0),
                  sum(d < 0 for d in diff), "mean paired change in error (K)",
                  round(np.mean(cost), 4) if cost else "-")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    fixed, fresh = (args.folder / f for f in ("fixed.csv", "fresh.csv"))
    if args.run:
        if fixed.exists() or fresh.exists():
            raise FileExistsError("Use a new folder for the two output files.")
        args.folder.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = pool.map(grid, [(m, s) for m in SIZES for s in p.SEEDS])
            write(fixed, "size seed stop error spread", rows)
            jobs = [(rule, c.LARGE, s) for rule in c.RULES for s in FRESH]
            trials = pool.map(c.trial, jobs)
            fields = "rule resident seed phase arm stop after_one final least most tail_mean error course"
            write(fresh, fields, (r for pair in trials for r in pair))
    review(read(fixed), read(fresh))
