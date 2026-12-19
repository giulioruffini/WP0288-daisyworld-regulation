"""Neutral mutation of a randomly chosen site when light no longer affects births."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from balance import grid
from step import s

DATES = [0, 400, 1200, 4000, 16000, 40000]


def run(n):
    x, K = grid(n)
    r = s.D / s.N
    M = (1 - r) * np.eye(x.size) + r * K.toarray()
    a0 = np.zeros_like(x)
    i = np.searchsorted(x, s.OPT)
    a0[i] = (s.OPT - x[i - 1]) / (x[i] - x[i - 1])
    a0[i - 1] = 1 - a0[i]
    prob = np.tile(a0[:, None], (1, len(DATES)))
    counts = np.asarray(DATES) * 10
    while counts.max() > 0:
        odd = counts % 2 == 1
        prob[:, odd] = M @ prob[:, odd]
        counts //= 2
        if counts.max() > 0:
            M = M @ M
    assert np.max(abs(prob.sum(axis=0) - 1)) < 2.0e-10
    results = []
    for t, p in zip(DATES, prob.T):
        mean = p @ x
        results.append(
            dict(
                cells=n,
                lifetimes=t,
                mean=mean,
                sd=(p @ (x - mean) ** 2) ** 0.5,
                black=p[0],
                white=p[-1],
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    table = pd.DataFrame([row for n in (500, 1000, 2000) for row in run(n)])
    table.to_csv(args.out, index=False, mode="x")
    print(table[table.cells == 2000].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
