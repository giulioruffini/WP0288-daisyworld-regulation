"""Reproduce the two illustrated histories and check the archived adults at four phases."""
import argparse
import csv
from pathlib import Path

import numpy as np

from study import N, D, PILOT, p
import four_detail
import robust
from confirm_hybrid import SIZE_EDGES as EDGES

HERE = Path(__file__).resolve().parent
LIFE = N // D
DATES = np.arange(p.STEPS - 200, p.STEPS, 50)
CASES = ("equal", "fast")
KEYS = ("3 + 20 lifetimes/reflect", "40+11")
FILES = ("robust.npz", "four_example.npz")


def adults(i):
    """Four samples of one population. Never pool runs or phases."""
    with np.load(PILOT / FILES[i], allow_pickle=False) as data:
        return np.stack([data[f"{KEYS[i]}/{q}"] for q in range(4)]).astype(float)


def compare_fields(row, path, identifiers):
    with (PILOT / path).open(newline="") as stream:
        match, = [r for r in csv.DictReader(stream)
                  if all(r[k] == str(row[k]) for k in identifiers)]
    assert set(row) == set(match)
    for k in set(row) - set(identifiers):
        np.testing.assert_allclose(float(row[k]), float(match[k]), rtol=0, atol=1e-12, err_msg=k)
    assert row["skipped"] == 0


def replay(i):
    """Record the distribution of log mutation size once per daisy lifetime."""
    counts = np.zeros((p.STEPS // LIFE, len(EDGES) - 1), dtype=np.uint16)
    assert N % D == 0 and LIFE == 10 and N <= np.iinfo(counts.dtype).max
    samples = adults(i)
    verified = []

    def observe(t, a, m):
        if t % LIFE:
            return
        if t == 0:
            assert np.all(a == p.sw.OPT) and np.all(m == p.START)
        counts[t // LIFE] = np.histogram(m, bins=EDGES)[0]
        if t in DATES:
            raw = np.stack((a, m)).astype(np.float32)
            np.testing.assert_array_equal(raw, samples[len(verified)])
            verified.append(t)

    if i == 0:
        case = ("3 + 20 lifetimes", .315, 200, .315, "reflect", True,
                p.LOW, p.HIGH, "reflect", 0)
        row, kept = robust.run(case, observe=observe)
        compare_fields(row, "robust.csv", ("light", "version", "seed"))
        assert row["split_dates"] == 24
    else:
        row, kept = four_detail.run((.504, .14, 1, True), observe=observe)
        compare_fields(row, "four_detail.csv", ("fast", "slow", "seed"))
        assert row["dates_both"] == 24
    assert len(kept) == 4 and np.array_equal(verified, DATES)
    assert np.all(counts.sum(1) == N)
    return counts


def check(path):
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == set(CASES)
        for i, label in enumerate(CASES):
            course = data[label]
            assert course.shape == (1200, 30) and np.all(course.sum(1) == N)
            assert course[0, np.searchsorted(EDGES, p.START) - 1] == N
            for t, (a, m) in zip(DATES, adults(i), strict=True):
                assert a.shape == m.shape == (N,) and np.all((0 <= a) & (a <= 1))
                # The archived snapshots use float32, including the upper limit.
                assert m.min() >= np.float32(p.LOW) and m.max() <= np.float32(p.HIGH)
                raw = np.histogram(np.clip(m, p.LOW, p.HIGH), EDGES)[0]
                np.testing.assert_array_equal(course[t // LIFE], raw)
    print("Both histories contain 1,200 censuses of 8,000 adults. All eight mutation-size histograms agree.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, help="Write the two histories to a new NPZ file.")
    args = cli.parse_args()
    archive = HERE / "split_course.npz"
    if args.replay:
        result = {name: replay(i) for i, name in enumerate(CASES)}
        with args.replay.open("xb") as f:
            np.savez_compressed(f, **result)
        check(args.replay)
        if archive.exists():
            with np.load(archive, allow_pickle=False) as old:
                for key in CASES:
                    np.testing.assert_array_equal(result[key], old[key], strict=True)
            print("Both replays match the archived counts.")
    else:
        check(archive)
