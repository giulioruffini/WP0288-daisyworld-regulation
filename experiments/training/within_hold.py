"""Measure how much of a four- or eight-update hold is spent correcting a reversal.

A diagnostic replay of Figure S11. Every reading is taken before replacement.
The first hold has no preceding reversal and is kept separately. Codes D and
E refer to the smooth and reordered exposure histories of Figure S10.
"""

from pathlib import Path
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from tasks import HERE, SEEDS, LENGTH, SWING, load, trial, sw

HISTORIES = ("smooth", "alternating")
TASKS = {"four": 4, "eight": 8}


def replay(job):
    name, seed, x = job
    for_task = []
    for task, width in TASKS.items():
        signs = np.tile(np.repeat([-1.0, 1.0], width), LENGTH // (2 * width))
        responses = []
        for direction in (1, -1):
            levels = sw.L0 * (1.0 + SWING * direction * signs)
            errors = trial(x, levels, seed)
            assert len(errors) == LENGTH
            responses.append(errors.reshape(-1, width))
        for phase in range(width):
            row = dict(history=name, seed=seed, task=task, elapsed=phase)
            # Retain separate contributions from the first hold and all switches.
            for field, a in zip(["first", "mirror"], responses, strict=True):
                row[field + "_initial"] = a[0, phase] ** 2
                row[field + "_later"] = a[1:, phase] @ a[1:, phase]
            row["rms"] = np.sqrt(
                (row["first_later"] + row["mirror_later"])
                / (2 * (len(responses[0]) - 1))
            )
            for_task.append(row)
    return for_task


def verify(rows, reference):
    by = ["history", "seed", "task"]
    table = rows.set_index(by + ["elapsed"]).sort_index()
    index = pd.MultiIndex.from_product([HISTORIES, SEEDS, TASKS], names=by)
    assert len(table) == len(HISTORIES) * len(SEEDS) * sum(TASKS.values())
    assert table.index.is_unique
    totals = rows.groupby(by).sum().loc[index]
    matches = reference[reference.matched == 1].set_index(by).loc[index]
    for field in ("first", "mirror"):
        np.testing.assert_allclose(
            totals[field + "_initial"] + totals[field + "_later"],
            matches[field + "_sse"],
            rtol=3e-13,
        )
    late = rows.first_later + rows.mirror_later
    samples = 2 * (LENGTH // rows.task.map(TASKS) - 1)
    np.testing.assert_allclose(rows.rms**2, late / samples, rtol=2e-13)
    for task, n in TASKS.items():
        df = rows.query("task==@task")
        assert df.groupby(by).size().eq(n).all()
        med = df.groupby(["elapsed", "history"]).rms.median().unstack()
        print(task, med.round(3), sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--scores", type=Path, default=HERE / "data/tasks.csv")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    if opt.out.exists():
        raise FileExistsError(opt.out)
    arrays = load(opt.data)
    jobs = [(h, s, arrays[h, s][1]) for h in HISTORIES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        rows = [row for block in pool.map(replay, jobs) for row in block]
    verify(pd.DataFrame(rows), pd.read_csv(opt.scores))
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    with opt.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
