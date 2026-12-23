"""Check gaps during evolution without communication (Supplement S1.4).

Forced inheritance fills every vacancy during evolution without competition.
Table 4B applies both criteria to later tests with the normal rule restored.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from failure_modes import evolve


def gaps(job):
    amp, seed = job
    _, paused, barren, _, longest = evolve(amp, seed, "no communication")
    return seed, paused, barren, longest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for amp, expected in ((.36, (0, 0)), (.63, (100, 8))):
            data = pd.read_csv(Path(__file__).parent / f"data/failure_{amp}.csv.gz")
            sample = data[data.arm == "no communication"].drop_duplicates("seed")
            result = pool.map(gaps, [(amp, s) for s in range(1, 101)])
            observed = pd.DataFrame(result, columns=["seed", "paused", "barren", "longest"])
            pd.testing.assert_frame_equal(observed.iloc[:, :3], sample[["seed","paused","barren"]].reset_index(drop=True))
            counts = (int(observed.paused.gt(0).sum()), int(observed.longest.max()))
            assert counts == expected, counts
            print(f"Amplitude {amp}: {counts[0]} populations paused. Longest gap: {counts[1]} updates.")
