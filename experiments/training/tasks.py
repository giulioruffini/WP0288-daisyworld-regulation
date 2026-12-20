"""Apply a common set of light sequences to the nine prepared populations.

The observations of interest are temperatures *before* each replacement.
Every trial starts from a fresh copy. Mutation stays off during testing.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np

from analysis import ARMS, HERE, SEEDS, load, sw

LENGTH = 240
SWING = 0.12
TASKS = ("mean", "held", "eight", "four", "two", "one", "shuffled")
HOLDS = dict(held=LENGTH, eight=8, four=4, two=2, one=1)


def schedules(seed):
    """The first sequence of each pair. The other interchanges dim and bright."""
    yield "mean", np.zeros(LENGTH, dtype=int)
    for name, length in HOLDS.items():
        yield name, 2 * ((np.arange(LENGTH) // length) % 2) - 1
    half = np.repeat([-1, 1], LENGTH // 2)
    yield "shuffled", np.random.default_rng([288, 201220, seed]).permutation(half)


def trial(initial, levels, seed):
    """Return all pre-replacement deviations up to the first failed update."""
    a = initial.copy()
    rng = np.random.default_rng([288, 181204, seed])
    e = []
    for level in levels:
        temp = sw.update(a, level, rng, False)
        if temp is None:
            break
        e.append(temp - sw.TOPT)
    return np.asarray(e)


def summarize(job, selected=TASKS):
    history, seed, matched, original = job
    out = []
    for name, signs in schedules(seed):
        if name not in selected:
            continue
        rows = []
        # The two mean-light schedules coincide exactly, including their random draws.
        for direction in (1, -1):
            levels = sw.L0 * (1.0 + direction * SWING * signs)
            e = rows[0] if name == "mean" and rows else trial(original, levels, seed)
            rows.append(e)
        x, y = rows
        row = dict(history=history, seed=seed, matched=matched, task=name)
        for label, series in zip(("first", "mirror"), rows, strict=True):
            row[label + "_count"] = len(series)
            row[label + "_sse"] = float(series @ series)
        for t in (0, 1, 2, 9):
            row["error" + str(t)] = (
                float(np.hypot(x[t], y[t]) / np.sqrt(2))
                if min(len(x), len(y)) > t
                else None
            )
        row["rms"] = (
            np.sqrt((row["first_sse"] + row["mirror_sse"]) / (2 * LENGTH))
            if min(len(x), len(y)) == LENGTH
            else None
        )
        out.append(row)
    return out


def compare(folder, out, workers):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = load(folder)
    jobs = [
        (name, seed, match, record[match])
        for (name, seed), record in records.items()
        for match in (1, 0)
    ]
    assert len(jobs) == len(SEEDS) * len(ARMS) * 2
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, block in enumerate(pool.map(summarize, jobs), 1):
            assert [r["task"] for r in block] == list(TASKS)
            rows.extend(block)
            if i % len(SEEDS) == 0:
                print(i, "of", len(jobs), "sets of trials", flush=True)
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Pairs of complete directions",
        sum(r["rms"] is not None for r in rows),
        "of",
        len(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("out", type=Path, help="A new CSV file")
    args = parser.parse_args()
    compare(args.data, args.out, args.workers)
