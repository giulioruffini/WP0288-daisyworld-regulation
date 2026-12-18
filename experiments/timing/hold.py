"""Hold the amplitude of an irradiance cycle fixed in paired populations from the transfer study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
NOTES = HERE.parent
sys.path.insert(0, str(NOTES / "paired"))
from transfer import DATA, HISTORIES, pairs
from switch import L0, N, OPT, PERIOD, distribution, snapshot, update, weather, write_csv

GRID = (0, 100, 150, 200, 225, 250, 275, 300, 325, 350, 375, 400, 450, 500, 550, 630)
HORIZONS = (30, 60, 120, 240, 480)
assert __debug__, "Keep Python checks enabled."


def starting_pairs():
    starts = {}
    with np.load(DATA / "gray/trajectories.npz") as archive:
        for seed, states in pairs():
            strength = archive[f"gradual_{seed}_L"]
            assert len(strength) == 18 * PERIOD
            x, y = [states[history, 1] for history in HISTORIES]
            assert x.shape == y.shape == (N,)
            assert abs(x.mean()-OPT) < 1e-12 and abs(y.mean()-OPT) < 1e-12
            starts[seed] = (x, y, strength)
    assert len(starts) == 83
    return starts


def full_test(seed, start, levels):
    x = start.copy()
    rng = np.random.default_rng([288, seed, 4812])
    for i, level in enumerate(levels):
        if update(x, level, rng, True) is None:
            return i
    return len(levels)


def run_one(seed, start, levels, challenge, horizon):
    a = start.copy()
    rng = np.random.default_rng([288, seed, 4811])
    scores = [distribution(a)[0]]
    status = snapshot(a, 0)
    steps = 0
    results = []
    for h in HORIZONS:
        if h > horizon:
            break
        for t in range(steps, h*PERIOD):
            if update(a, levels[t], rng, True) is None:
                break
            steps += 1
            if steps % PERIOD == 0:
                scores.append(distribution(a)[0])
        ok = steps == h*PERIOD
        split = np.asarray(scores) > .35
        assert len(split) == steps//PERIOD + 1
        streak = len(split)-1-max((i for i, val in enumerate(split) if not val), default=-1)
        rows = dict(horizon=h, start_split=status["split"], start_gray=status["returned"],
                    complete=int(ok), updates=steps, split=int(ok and streak >= 3),
                    continuous=int(ok and split.all()), final_split=int(ok and split[-1]),
                    final_six="".join(map(str, split[-6:].astype(int))) if ok else "",
                    score=scores[-1] if ok else "", streak=streak if ok else "",
                    sd=float(a.std()) if ok else "", mean=float(a.mean()) if ok else "",
                    replay_steps="", ready="")
        if h == 120:
            steps_on_replay = full_test(seed, a, challenge) if ok else 0
            rows.update(replay_steps=steps_on_replay if ok else "", ready=int(steps_on_replay == len(challenge)))
        results.append(rows)
        if not ok:
            # Beyond failure the record is censored. Do not retry the lost update.
            for later in HORIZONS:
                if h < later <= horizon:
                    results.append(dict(rows, horizon=later, ready=0 if later == 120 else ""))
            break
    return results


def job(args):
    seed, amp, mode, horizon, (x, y, challenge) = args
    t = np.arange(horizon*PERIOD)
    levels = L0 + (amp/1000.)*np.sin(2*np.pi*t/PERIOD)
    if mode == "weather":
        noise = np.random.default_rng([288, seed, 4813]).standard_normal(len(t))
        levels *= 1 + weather(noise, None)
    data = []
    for hist, a in zip(HISTORIES, (x, y)):
        for row in run_one(seed, a, levels, challenge, horizon):
            data.append(dict(future=mode, seed=seed, amplitude=f"{amp/1000.:.3f}", history=hist, **row))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--grid", nargs="+", type=int, choices=GRID, default=GRID,
                        help="absolute amplitudes in thousandths")
    parser.add_argument("--horizon", type=int, choices=(120,480), default=120)
    parser.add_argument("--mode", choices=("sine","weather"), default="sine")
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    starts = starting_pairs()
    chosen = sorted(starts if args.seeds is None else set(args.seeds))
    assert all(s in starts for s in chosen)
    jobs = ((s, amp, args.mode, args.horizon, starts[s]) for amp in args.grid for s in chosen)
    begin = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for name, group in groupby(pool.map(job, jobs), key=lambda x:x[0]["amplitude"]):
            rows = [r for pair in group for r in pair]
            assert len(rows) == len(chosen)*2*sum(h <= args.horizon for h in HORIZONS)
            write_csv(args.out/f"{name}.csv", rows)
            print(name, round(time.monotonic()-begin, 1), "s", end=" ")
            for hist in HISTORIES:
                part = [r for r in rows if r["history"]==hist and r["horizon"]==args.horizon]
                cols = ("complete","split","continuous","ready") if args.horizon==120 else ("complete","split","continuous")
                print(hist, [sum(r[k] for r in part) for k in cols], end=" ")
            print(flush=True)


if __name__ == "__main__":
    main()
