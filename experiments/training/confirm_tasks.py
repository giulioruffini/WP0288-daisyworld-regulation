"""Repeat the eight- versus four-update comparison on fresh, unselected starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from analysis import match_mean
from simulate import ARMS, PREP, STEPS, expose
from tasks import summarize

FRESH = tuple(range(324001, 324049))
PRIMARY = ("eight", "four")


def check(job):
    name, seed = job
    completed, _, _, prepared, _ = expose(job)
    item = dict(history=name, seed=seed, completed=completed)
    rows = []
    for matching in (1, 0):
        base = dict(**item, matched=matching)
        if completed != STEPS + PREP:
            rows.extend(dict(**base, task=t) for t in PRIMARY)
            continue
        initial = match_mean(prepared)[0] if matching else prepared
        trial = summarize((name, seed, matching, initial), PRIMARY)
        rows.extend(dict(row, completed=completed) for row in trial)
    return rows


def run(out, workers):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed) for seed in FRESH for name in ARMS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, group in enumerate(pool.map(check, jobs), 1):
            rows.extend(group)
            if index % (len(ARMS) * 4) == 0:
                print(index, "of", len(jobs), "populations", flush=True)
    columns = [
        "history",
        "seed",
        "completed",
        "matched",
        "task",
        "first_count",
        "first_sse",
        "mirror_count",
        "mirror_sse",
        "error0",
        "error1",
        "error2",
        "error9",
        "rms",
    ]
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Completed exposure and preparation",
        sum(r["completed"] == STEPS + PREP for r in rows[::4]),
        "of",
        len(jobs),
    )
    print(
        "Pairs of complete directions",
        sum(r.get("rms") is not None for r in rows),
        "of",
        len(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("out", type=Path, help="A new CSV file")
    args = p.parse_args()
    run(args.out, args.workers)
