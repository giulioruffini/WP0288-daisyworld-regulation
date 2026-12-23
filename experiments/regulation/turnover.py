"""Identify the last adult present when the light cycle reached full amplitude.

Replay the two original schedules at the archived revision. Record the sites
vacated in each update without changing any draws. A mark belongs to the
adult, so replacement erases it even if the offspring has the same shade.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import cohorts as archive
from tables import check_csv_bytes


def setup(folder):
    global sw
    sys.path.insert(0, folder)
    import switch as sw
    assert Path(sw.__file__).parent == Path(folder)
    assert (sw.N, sw.D, sw.PERIOD) == (8000, 800, 30)


class Vacancies:
    """Pass through the archived random stream and record the first loss of each adult."""
    def __init__(self):
        self.first = np.zeros(sw.N, dtype=int)
        self.time = 0

    def choice(self, *args, **kwargs):
        sampled = self.rng.choice(*args, **kwargs)
        if kwargs.get("replace", True) is False:
            assert args == (sw.N, sw.D)
            if self.time > 0:
                new = sampled[self.first[sampled] == 0]
                self.first[new] = self.time
        return sampled

    def normal(self, *args, **kwargs):
        return self.rng.normal(*args, **kwargs)


def replay(record):
    marks = Vacancies()
    start = 28 * sw.PERIOD
    midpoint = 37 * sw.PERIOD
    end = 46 * sw.PERIOD
    counts = []
    initial = np.empty(sw.N)
    cleared = 0
    failure = None
    update = sw.update
    still_same = np.ones(sw.N, dtype=bool)

    def observed(a, level, rng, *args, **kwargs):
        nonlocal cleared, failure
        # Independently verify the disappearance of every marked adult.
        # A change in shade proves replacement, even though replacement
        # can preserve the shade. Only the last disappearance need agree.
        if marks.time == 0:
            initial[:] = a
        if 0 < marks.time <= midpoint - start:
            still_same[a != initial] = False
            if not still_same.any() and not cleared:
                cleared = marks.time
        if marks.time >= 0 and marks.time % (sw.PERIOD // 2) == 0:
            counts.append(int((a >= .5).sum()))
        marks.rng = rng
        marks.time += 1
        result = update(a, level, marks, *args, **kwargs)
        if result is None:
            # At a stop, update has vacated no sites. Check the actual
            # temperature of every adult independently of the guard on sum(w).
            mean = a.mean()
            temp = (sw.S * level * (1 - mean) / sw.SIG)**.25
            local = temp + sw.Q * (mean - a)
            assert np.all(1 - sw.K * (local - sw.TOPT)**2 <= 0)
            assert local.min() > sw.TOPT or local.max() < sw.TOPT
            failure = "hot" if local.min() > sw.TOPT else "cold"
        return result

    # Every random call still goes through switch.py's generator. The
    # archived digest and time of the first interruption must agree.
    marks.time = -start
    sw.update = observed
    try:
        a, light, _, temperatures, _, stop = sw.start(
            record["seed"], record["history"], identical=True)
    finally:
        sw.update = update
    assert stop == record["steps"] and bool(record["established"]) == (a is not None)
    if a is None:
        assert failure in ("cold", "hot")
        return dict(history=record["history"], seed=record["seed"],
                    failure=failure, first_failed_update=stop + 1)
    assert failure is None
    assert stop == end and sha256(a.astype("<f8").tobytes()).hexdigest() == record["sha256"]
    counts.append(int((a >= .5).sum()))
    assert len(counts) == 37
    changes = np.diff(counts)
    assert np.all(changes[::2] > 0) and np.all(changes[1::2] < 0)
    assert marks.first.min() == 1 and (marks.first == 1).sum() == sw.D
    assert marks.first.max() == cleared <= midpoint - start
    gray = (sw.S * light * (1. - sw.gray_albedo(sw.L0)) / sw.SIG)**.25

    def rms(values):
        return np.sqrt(np.mean((values - sw.TOPT)**2))

    return dict(history=record["history"], seed=record["seed"],
                last_replacement=marks.first.max(),
                bright_increases=(changes[::2] > 0).sum(),
                dim_decreases=(changes[1::2] < 0).sum(),
                living_rms_K=rms(temperatures[start:]), fixed_rms_K=rms(gray[start:]),
                living_last9_K=rms(temperatures[midpoint:]), fixed_last9_K=rms(gray[midpoint:]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--write", action="store_true", help="Create a new CSV without replacing one")
    args = parser.parse_args()
    archive.args = args
    status = archive.table(archive.GRAY_FILES + "status.csv")
    assert len(status) == 200 and not status.duplicated(["history", "seed"]).any()
    with TemporaryDirectory() as work:
        (Path(work) / "switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
        with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(work,)) as pool:
            rows = list(pool.map(replay, status.to_dict("records")))

    failures = pd.DataFrame([r for r in rows if "failure" in r])
    counts = failures.groupby(["history", "failure"]).size().unstack()
    assert counts.loc[["gradual", "late"], ["cold", "hot"]].values.tolist() == [[9, 8], [64, 11]]
    print("Every adult was outside the reproductive range at the first missed update.")
    print(counts.to_string())
    frame = pd.DataFrame([r for r in rows if "failure" not in r]).sort_values(["history", "seed"])
    assert frame.groupby("history").size().to_dict() == {"gradual": 83, "late": 25}
    reference = pd.read_csv(Path(__file__).parent / "exposure_starts.csv")
    cols = ["history", "seed"]
    recorded = reference[reference.completed.eq(0)].set_index(cols).sort_index()
    pd.testing.assert_series_equal(failures.set_index(cols).sort_index().first_failed_update,
                                   recorded.first_failed_update, check_dtype=False)
    for field in ("living_rms_K", "fixed_rms_K"):
        np.testing.assert_allclose(frame.set_index(cols)[field],
            reference[reference.completed.eq(1)].set_index(cols).sort_index()[field], atol=5.1e-9, rtol=0.)
    print(frame.groupby("history").last_replacement.agg(["min", "median", "max"]))
    print(frame.groupby("history")[["living_last9_K", "fixed_last9_K"]].mean())
    print("Smaller error in the last nine cycles", (frame.living_last9_K < frame.fixed_last9_K).sum())
    raw = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    file = args.out / "turnover.csv"
    if args.write:
        args.out.mkdir(exist_ok=True, parents=True)
        with file.open("xb") as stream:
            stream.write(raw)
    check_csv_bytes(file, raw)
    print("turnover.csv", len(frame), sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
