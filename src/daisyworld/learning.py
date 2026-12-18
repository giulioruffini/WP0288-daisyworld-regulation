"""Follow the response to the same new challenges along each uninterrupted history."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from binary import load_csv
from rechallenge import match_mean
from switch import HERE as CODE, L0, LENGTH, OPT, N, TOPT, start, update, snapshot, write_csv

CHECKS = ("mean", "sd", "score", "central")
STAGES = ("founding", "seasons", "constant", "return")
if not __debug__:
    raise RuntimeError("Keep Python checks enabled.")


def continue_path(a, levels, seed, stage, reference):
    rng = np.random.default_rng([288, seed, stage])
    b = a.copy()
    for j, light in enumerate(levels):
        if update(b, light, rng, True) is None:
            assert j == int(reference["steps"]) and reference["complete"] == "0"
            return None
    assert len(levels) == int(reference["steps"]) and reference["complete"] == "1"
    values = snapshot(b, len(levels))
    for k in CHECKS:
        assert values[k] == float(reference[k])
    return b


def follow(job):
    seed, history, status, constant, restore, expected = job
    a, levels, _, _, _, stop = start(seed, history, identical=True)
    assert stop == int(status["steps"]) and (a is None) == (expected is None)
    if a is None:
        return []
    assert np.array_equal(a, expected)
    b = continue_path(a, np.full(LENGTH, L0), seed, 202, constant)
    assert b is not None
    c = continue_path(b, levels, seed, 203, restore)
    steps = (np.full(N, OPT), a, b, c)
    # Trial copies never enter the trajectory above.
    rows = []
    draws = np.random.default_rng([288, seed, 4912]).uniform(.08, .16, 16)
    for stage, pop in zip(STAGES, steps):
        if pop is None:
            continue
        x = pop.copy()
        prep = np.random.default_rng([288, seed, 4911])
        for _ in range(10):
            temperature = update(x, L0, prep, False)
            assert temperature is not None
        for match, state in enumerate((x, match_mean(x)[0])):
            errors = {p: [] for p in ("dim", "bright", "steady")}
            missing = 0
            maxdiff = 0.
            for j, u in enumerate(draws):
                for name, shift in (("dim", -u), ("bright", u), ("steady", 0.)):
                    y = state.copy()
                    rng = np.random.default_rng([288, seed, 4913, j])
                    for k in range(10):
                        T = update(y, L0*(1+shift), rng, False)
                        if T is None:
                            missing += 1
                            break
                        if not k:
                            maxdiff = max(maxdiff, abs(T - TOPT*(1+shift)**.25))
                    else:
                        errors[name].append((T-TOPT)**2)
            if match:
                assert maxdiff < 1.e-10
            errors["changed"] = errors["dim"] + errors["bright"]
            rms = {name: float(np.sqrt(np.mean(vals))) if len(vals) == (32 if name=="changed" else 16)
                   else "" for name, vals in errors.items()}
            rows.append(dict(seed=seed, history=history, survives=int(c is not None),
                             stage=stage, matched=match, start_mean=float(state.mean()),
                             start_sd=float(state.std()), max_first_difference=maxdiff,
                             missing=missing, **rms))
    return rows


def jobs(data):
    refs = {(int(r["seed"]), r["history"], r["arm"]): r for r in load_csv(data/"outcomes.csv")}
    with np.load(data/"trajectories.npz") as archive:
        for record in load_csv(data/"status.csv"):
            seed, history = int(record["seed"]), record["history"]
            a = archive[f"{history}_{seed}_population"] if int(record["established"]) else None
            yield seed, history, record, refs.get((seed,history,"constant")), refs.get((seed,history,"restore")), a


def report(rows):
    assert not sum(int(r["missing"]) for r in rows), "Report incomplete challenge trials."
    for history in ("gradual", "late"):
        for matched in (0, 1):
            values = {(int(r["seed"]),r["stage"]): r for r in rows if r["history"]==history
                      and int(r["matched"])==matched}
            all_seeds = sorted(s for s, d in values if d=="founding")
            survivors = [s for s in all_seeds if (s,"return") in values]
            assert len(values)==len(all_seeds)*3+len(survivors)
            print(history, "matched", matched, "entered", len(all_seeds), "returned", len(survivors))
            for group, dates in ((all_seeds,STAGES[:3]),(survivors,STAGES)):
                for name in ("changed","steady"):
                    a = np.array([[float(values[s,d][name]) for d in dates] for s in group])
                    better = np.diff(a, axis=1)*np.array([-1,1,-1])[:len(dates)-1] > 0
                    print(name, "medians", np.median(a,axis=0).round(3),
                          "fall/rise/fall", better.sum(axis=0), "all", better.all(axis=1).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--data", type=Path, default=CODE/"data/gray")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        with args.dest.open() as f:
            report(list(csv.DictReader(f)))
    else:
        assert not args.dest.exists()
        tasks = list(jobs(args.data))
        assert len(tasks)==200 and len({(s,h) for s,h,*_ in tasks})==200
        with ProcessPoolExecutor(args.workers) as pool:
            result = [row for batch in pool.map(follow, tasks) for row in batch]
        write_csv(args.dest, result)
        report(result)
