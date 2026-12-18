"""Vary the period of prior irradiance at fixed age."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rhythms import trial, NREAD
from switch import N, L0, OPT, TOPT, update, snapshot, weather, write_csv
from rechallenge import match_mean
from transfer import DATA

PERIODS = (20, 30, 60)
AMPLITUDES = (.36, .63)
RAMP, AGE = 840, 1380
if not __debug__:
    raise RuntimeError("Enable assertions for the paired tests.")


def grow(seed, amplitude, period):
    stream = np.random.default_rng(seed)
    stream.normal(OPT, .02, N)  # Match the unused founder draws in the original protocol.
    a = np.full(N, OPT)
    t = np.arange(AGE)
    err = weather(stream.normal(0, 1, AGE), None)
    envelope = amplitude * np.clip(t / RAMP, 0, 1)
    assert RAMP % period == AGE % period == 0
    levels = (L0 + envelope*np.sin(2*np.pi*t/period))*(1+err)
    for count, value in enumerate(levels):
        if update(a, value, stream, True) is None:
            return count, None
    return AGE, a


def challenge(seed, a, period):
    assert (NREAD // 2) % period == 0
    wave = .12*np.sin(2*np.pi*np.arange(NREAD)/period)
    readings = [trial(seed, a, L0*(1+sign*wave)) for sign in (1, -1)]
    count = sum(map(len, readings))
    if count < 2*NREAD:
        return count, "", ""
    squared = (np.array(readings)-TOPT)**2
    return count, float(np.sqrt(squared.mean())), float(np.sqrt(squared[:, NREAD//2:].mean()))


def run(seed):
    rows, tests, original = [], [], None
    for amplitude in AMPLITUDES:
        for period in PERIODS:
            steps, a = grow(seed, amplitude, period)
            key = dict(seed=seed, amplitude=amplitude, exposure=period)
            row = dict(**key, steps=steps, prepared=0)
            rows.append(row)
            if a is None:
                continue
            if (amplitude, period) == (.63, 30):
                original = a.copy()
            state = snapshot(a, steps)
            row.update(sd=state["sd"], mean=state["mean"], split=state["split"])
            r = np.random.default_rng([288, seed, 202])
            if any(update(a, L0, r, True) is None for _ in range(3)):
                continue
            corrected, shrink = match_mean(a)
            row.update(prepared=1, initial=a.mean(), adjusted_sd=corrected.std(), shrink=shrink)
            for matched, a0 in ((1, corrected), (0, a)):
                for p in PERIODS:
                    count, error, last = challenge(seed, a0, p)
                    tests.append(dict(**key, matched=matched, test=p, count=count,
                                      error=error, last=last))
    return rows, tests, original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int, choices=range(1,101), default=100, metavar="N")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    with (DATA/"founders.csv").open() as f:
        status = {int(r["seed"]): int(r["steps"]) for r in csv.DictReader(f)
                  if r["founder"] == "identical" and r["arm"] == "gradual"}
    with (HERE.parent/"data/rhythms.csv").open() as f:
        old = {(int(r["seed"]), int(r["period"])): float(r["cycled"]) for r in csv.DictReader(f)}
    assert sorted(status) == list(range(7, 107))
    rows, tests, checked = [], [], set()
    started = time.monotonic()
    seeds = sorted(status)[:args.limit]
    with np.load(DATA/"founders.npz") as archive, ProcessPoolExecutor(args.workers) as pool:
        for i, (records, probes, state) in enumerate(pool.map(run, seeds), 1):
            seed = seeds[i-1]
            assert len(records) == 6 and all(r["seed"] == seed for r in records)
            reference = next(r for r in records if (r["amplitude"],r["exposure"]) == (.63, 30))
            assert reference["steps"] == status[seed]
            if status[seed] == AGE:
                assert np.array_equal(state, archive[f"identical_gradual_{seed}_population"])
            else:
                assert state is None
            for t in probes:
                if (t["amplitude"],t["exposure"],t["matched"]) == (.63,30,1):
                    key = (seed, t["test"])
                    assert t["error"] == old[key]
                    checked.add(key)
            rows.extend(records)
            tests.extend(probes)
            if i % 10 == 0 or i == len(seeds):
                print(i, "seeds complete after", round(time.monotonic()-started, 1), "s", flush=True)
    assert checked == {(s,p) for s,p in old if s in seeds and p in PERIODS}
    print(len(checked), "repeated probes agree exactly")
    write_csv(args.out/"histories.csv", rows)
    write_csv(args.out/"challenges.csv", tests)


if __name__ == "__main__":
    main()
