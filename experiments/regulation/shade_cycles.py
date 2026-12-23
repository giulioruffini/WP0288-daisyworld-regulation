"""Recover the shade distributions during evolution for the paired histories of Figure 4 and Table S2."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import cohorts as archive
import feedback_history as history


def count(row):
    # A bin covers 0.01 in albedo. The last bin includes 1.
    bins = np.zeros((46,100), dtype=np.int64)
    def visit(j, a):
        idx = np.minimum((a*100).astype(np.int64), 99)
        bins[j//30] += np.bincount(idx, minlength=100)
    last, _ = history.recover(row, observe=visit)
    assert np.all(bins.sum(1) == 30*8000)
    assert history.digest(last) == row["sha256"]
    return row["signal"], bins


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    archive.args = args
    h = archive.experiment("temperature/data/histories.csv")
    h = h.query("series=='sine' and signal in ['closed','separate']")
    assert len(h) == 200 and h.strict.eq(1).all()
    assert h.groupby("seed").signal.nunique().eq(2).all() and set(h.seed)==set(range(12001,12101))
    total = {s:np.zeros((46,100), dtype=np.int64) for s in ("closed","separate")}
    with TemporaryDirectory() as work:
        (Path(work) / "switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
        with ProcessPoolExecutor(args.workers, initializer=history.setup, initargs=(work,)) as pool:
            for mode, counts in pool.map(count, h.to_dict("records")):
                total[mode] += counts
    out = []
    for mode, rows in total.items():
        assert np.all(rows.sum(1)==24000000)
        for i, row in enumerate(rows,1):
            out.append([mode, i, *row])
    archived = pd.DataFrame(out, columns=["evolution","cycle"] + [f"bin{i:02}" for i in range(100)])
    history.write_or_check(args, archived, "shade_cycles.csv")


if __name__ == "__main__":
    main()
