"""Does the evolved mutation size depend on how the trait is copied or on where it starts?

Three regimes (steady light, cycles of 3 lifetimes, cycles of 20 lifetimes), 12 runs each, with
the copying error of the trait at 2% and 10% (pilot: 5%), and with founders at 0.05 in place of
0.008. Same rules as pilot.py otherwise.

    python3 sensitivity.py OUT.csv
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pilot

REGIMES = (("steady", 0, 0.), ("3 lifetimes", 30, .63), ("20 lifetimes", 200, .63))
SETTINGS = (("copy error 2%", .02, .008), ("copy error 10%", .10, .008), ("founders at 0.05", .05, .05))


def run(job):
    label, copy, start, name, period, amp, seed = job
    pilot.COPY, pilot.START = copy, start
    row = pilot.run((name, period, amp, True, seed))
    row["setting"] = label
    return row


if __name__ == "__main__":
    jobs = [(label, copy, start, name, period, amp, seed) for label, copy, start in SETTINGS
            for name, period, amp in REGIMES for seed in pilot.SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs, chunksize=2))
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'setting':>18s} " + " ".join(f"{name:>26s}" for name, *_ in REGIMES))
    for label, *_ in SETTINGS:
        cells = []
        for name, *_ in REGIMES:
            g = np.array([r["mutation"] for r in rows if r["setting"] == label and r["condition"] == name])
            cells.append(f"{np.median(g):.4f} ({g.min():.4f}-{g.max():.4f})")
        print(f"{label:>18s} " + " ".join(f"{c:>26s}" for c in cells))
