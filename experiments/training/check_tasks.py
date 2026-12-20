"""Verify the common trials, rank comparisons and exposure snapshots."""

import numpy as np
import pandas as pd

from tasks import ARMS, HERE, HOLDS, LENGTH, SEEDS, SWING, TASKS, schedules, sw
from confirm_tasks import FRESH, PRIMARY, PREP, STEPS

DATA = HERE / "data"
BY = ["history", "seed", "matched"]


def verify_schedules():
    for seed in SEEDS + FRESH:
        plans = dict(schedules(seed))
        assert tuple(plans) == TASKS
        for name, a in plans.items():
            assert len(a) == LENGTH
            if name == "mean":
                assert np.all(a == 0)
                continue
            assert np.count_nonzero(a == 1) + np.count_nonzero(-a == 1) == LENGTH
            if name != "held":
                assert a.sum() == 0
            if name in HOLDS:
                width = HOLDS[name]
                np.testing.assert_array_equal(
                    np.flatnonzero(np.diff(a)) + 1, np.arange(width, LENGTH, width)
                )


def check_trials(filename, seeds, tasks):
    rows = pd.read_csv(DATA / filename)
    ix = pd.MultiIndex.from_product([ARMS, seeds, (1, 0), tasks], names=BY + ["task"])
    assert rows.set_index(BY + ["task"]).index.sort_values().equals(ix.sort_values())
    if "completed" in rows:
        interrupted = rows[rows.completed < STEPS + PREP]
        assert interrupted[
            ["history", "seed", "completed"]
        ].drop_duplicates().values.tolist() == [["levels3", 324029, 1895]]
        assert len(interrupted) == 2 * len(tasks)
        assert interrupted[["first_count", "mirror_count", "rms"]].isna().all().all()
        rows = rows[rows.completed == STEPS + PREP]
        assert len(rows) == 431 * 2 * len(tasks)
    assert rows.first_count.eq(LENGTH).all() and rows.mirror_count.eq(LENGTH).all()
    np.testing.assert_allclose(
        rows.rms**2, (rows.first_sse + rows.mirror_sse) / (2 * LENGTH), rtol=3e-14
    )
    all_gray = sw.TOPT * (np.array([1 - SWING, 1 + SWING]) ** 0.25 - 1)
    reference = np.sqrt(np.mean(all_gray**2))
    matching = rows[rows.matched == 1]
    np.testing.assert_allclose(
        matching.error0,
        np.where(matching.task == "mean", 0, reference),
        atol=1e-10,
        rtol=0.0,
    )
    # Each new trial restarts the same two population copies up to the first switch.
    for field, dwell in [("error0", 1), ("error1", 2), ("error2", 4)]:
        subset = rows[rows.task.isin([key for key, v in HOLDS.items() if v >= dwell])]
        assert subset.groupby(BY)[field].nunique().eq(1).all()
    for match, group in rows.groupby("matched"):
        table = group.pivot(index="seed", columns=["task", "history"], values="rms")
        table = table.dropna()  # A ranking requires all nine exposures.
        assert len(table) == (47 if "completed" in rows else 48)
        # A tie counts as a failure, even if E comes first in column order.
        e = "alternating"
        a, b = (table[t] for t in PRIMARY)
        gaps = (
            a.drop(columns=e).min(axis=1) - a[e],
            b[e] - b.drop(columns=e).max(axis=1),
        )
        assert np.all((gaps[0] > 0) & (gaps[1] > 0))
        print(
            filename,
            "matched",
            match,
            "strict reversals",
            len(a),
            "narrowest margins in K",
            *(round(x.min(), 4) for x in gaps),
        )
    if "held" in tasks:
        original = pd.read_csv(DATA / "summary.csv").set_index(BY).sort_index()
        held = rows[rows.task == "held"].set_index(BY).sort_index()
        assert held.index.equals(original.index)
        for t in ("error0", "error1", "error2"):
            np.testing.assert_allclose(held[t], original[t], atol=2e-13, rtol=0.0)
        assert np.all(rows[rows.task.isin(["four", "two", "one"])].rms > reference)
        print("Fixed gray, RMS in K", reference)
        print(
            matching.groupby(["history", "task"])
            .rms.median()
            .unstack()
            .loc[list(ARMS), list(tasks)]
            .round(3)
            .to_string()
        )


def acquisition():
    folder = HERE.parent / "fast_cycles/data"
    tests = pd.read_csv(folder / "intact.csv").query('condition=="training"')
    exposure = pd.read_csv(folder / "learning.csv")
    merged = exposure[["time", "seed", "split"]].merge(
        tests,
        on=["time", "seed"],
        validate="one_to_one",
        suffixes=("_exposure", "_prepared"),
    )
    assert len(merged) == len(tests) == len(exposure)
    for cycle, visible, rapid in [(17, 83, 0), (26, 80, 83)]:
        x = merged[merged.time == cycle * sw.PERIOD]
        assert len(x) == 83 and x.split_exposure.sum() == visible
        assert x.settling.eq(10).all() and x.split_prepared.sum() == len(x)
        assert x.complete.eq(2).all() and (x.error2 <= x.error0 / 2).sum() == rapid
        print(
            "Cycle",
            cycle,
            "split before preparation",
            visible,
            "after",
            x.split_prepared.sum(),
            "rapid",
            rapid,
            "median two-update error in K",
            x.error2.median(),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    assert set(FRESH).isdisjoint(SEEDS)
    verify_schedules()
    check_trials("tasks.csv", SEEDS, TASKS)
    check_trials("confirmation.csv", FRESH, PRIMARY)
    acquisition()
