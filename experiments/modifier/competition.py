"""Compete two fixed mutation sizes without any copying error in the sizes."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from study import N, D, PERIOD, AMP, p, sw

SMALL, LARGE = .002, .16
INTRODUCED = N // 100
PHASES = {"rising": 0, "falling": PERIOD // 2}
RULES = ("clip", "reflect")
LENGTH = 20 * PERIOD
LAST = 5 * PERIOD
STARTS = range(12)
t = np.arange(p.STEPS + PERIOD + LENGTH)
LIGHT = p.L0 + AMP * np.minimum(1., t / p.RISE) * np.sin(2 * np.pi * t / PERIOD)


def step(a, tag, j, resident, marked, rule, rng):
    """Update adults in place. A null result ends the history at the first missed birth."""
    A = a.mean()
    T = (sw.S * LIGHT[j] * (1 - A) / sw.SIG) ** .25
    w = np.maximum(0., 1 - sw.K * (T + sw.Q * (A - a) - p.TOPT) ** 2)
    if w.sum() < 1e-9:
        return None
    deaths = rng.choice(N, D, replace=False)
    parents = rng.choice(N, D, p=w / w.sum())
    if tag is None:
        size = resident
    else:
        inherited = tag[parents]
        size = np.where(inherited, marked, resident)
        tag[deaths] = inherited
    raw = a[parents] + rng.normal(0, 1, D) * size
    if rule == "reflect":
        val = np.abs(raw) % 2
        a[deaths] = np.where(val > 1., 2. - val, val)
    else:
        a[deaths] = np.clip(raw, 0., 1.)
    return T


def branch(start, parents, base, phase, seed, resident, marked, rule, neutral):
    a, tag = parents.copy(), base.copy()
    size = resident if neutral else marked
    rng = np.random.default_rng([288, 1218, 553, seed, PHASES[phase]])
    num, temp = np.empty(LENGTH, dtype=int), np.empty(LENGTH)
    for k in range(LENGTH):
        T = step(a, tag, start + k, resident, size, rule, rng)
        if T is None:
            return dict(stop=start + k + 1)
        num[k], temp[k] = tag.sum(), T
    last = num[-LAST:]
    return dict(stop=0, after_one=num[PERIOD-1], final=num[-1],
                least=last.min(), most=last.max(), tail_mean=last.mean(),
                error=np.sqrt(np.mean((temp[-LAST:] - p.TOPT) ** 2)),
                course=" ".join(str(n) for n in num[PERIOD-1::PERIOD]))


def trial(job):
    rule, resident, seed = job
    marked = LARGE if resident == SMALL else SMALL
    a = np.full(N, sw.OPT)
    rng = np.random.default_rng([288, 1218, 551, seed])
    rows = []
    stop = j = 0
    for phase, offset in PHASES.items():
        start = p.STEPS + offset
        while j < start and not stop:
            if step(a, None, j, resident, None, rule, rng) is None:
                stop = j + 1
            j += 1
        # The same adults and shades are used in each pair of future histories.
        select = np.random.default_rng([288, 1218, 552, seed, offset])
        tag = np.zeros(N, dtype=bool)
        tag[select.choice(N, INTRODUCED, replace=False)] = True
        for neutral in (False, True):
            outcome = (dict(stop=stop) if stop else
                       branch(start, a, tag, phase, seed, resident, marked, rule, neutral))
            rows.append(dict(rule=rule, resident=resident, seed=seed, phase=phase,
                             arm="neutral" if neutral else "other", **outcome))
    return rows


def summary(rows):
    keys = [(r["rule"], float(r["resident"]), r["phase"], int(r["seed"]), r["arm"])
            for r in rows]
    data = dict(zip(keys, rows))
    assert len(data) == len(rows) == len(STARTS) * 2 * len(RULES) * len(PHASES) * 2
    for r in rows:
        if not int(r["stop"]):
            nums = [int(x) for x in r["course"].split()]
            assert len(nums) == 20 and int(r["after_one"]) == nums[0] and int(r["final"]) == nums[-1]
            assert 0 <= int(r["least"]) <= float(r["tail_mean"]) <= int(r["most"]) <= N
            assert int(r["least"]) <= nums[-1] <= int(r["most"])
            for i, n in enumerate(nums):
                assert 0 <= n <= N
                if n in (0, N):
                    assert all(v == n for v in nums[i:])
    print("rule resident phase condition complete lost above_1% both_10% final_% error_K")
    for rule in RULES:
        for resident in (SMALL, LARGE):
            for phase in PHASES:
                for arm in ("other", "neutral"):
                    allrows = [data[rule, resident, phase, seed, arm] for seed in STARTS]
                    part = [r for r in allrows if not int(r["stop"])]
                    print(rule, resident, phase, arm, len(part),
                          sum(int(r["final"]) == 0 for r in part),
                          sum(int(r["final"]) > INTRODUCED for r in part),
                          sum(int(r["least"]) >= .1*N and int(r["most"]) <= .9*N for r in part),
                          round(100*np.median([int(r["final"]) for r in part])/N, 2) if part else "-",
                          round(np.median([float(r["error"]) for r in part]), 3) if part else "-")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.run:
        if args.file.exists():
            raise FileExistsError(args.file)
        jobs = [(rule, res, s) for rule in RULES for res in (SMALL, LARGE) for s in STARTS]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for result in pool.map(trial, jobs) for r in result]
        summary(rows)
        with args.file.open("x", newline="") as out:
            cols = "rule resident seed phase arm stop after_one final least most tail_mean error course"
            w = csv.DictWriter(out, cols.split(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with args.file.open() as src:
            summary(list(csv.DictReader(src)))
