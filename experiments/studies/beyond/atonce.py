"""Do the populations that receive the full cycles at once end with two groups? A check for the
statement in the subsection; same runs as trial 4 of pilot.py, with the distribution scored at the end.

    python3 atonce.py OUT.csv
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pilot
from pilot import Planet, starting, sw


def run(job):
    name, seed = job
    a, levels, rng = starting(seed, "full")
    T, done = Planet(name, a, rng).follow(levels)
    return dict(variant=name, seed=seed, complete=int(done.all()), skipped=int((~done).sum()),
                split=int(sw.distribution(a)[0] > .35), spread=float(a.std()), error=pilot.rms(T[-pilot.LAST:]))


if __name__ == "__main__":
    jobs = [(name, seed) for name in ("paper", "both") for seed in pilot.SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs, chunksize=5))
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name in ("paper", "both"):
        x = [r for r in rows if r["variant"] == name]
        c = [r for r in x if r["complete"]]
        print(f"{name}: complete {len(c)} of {len(x)}; two groups in {sum(r['split'] for r in c)} of the complete and {sum(r['split'] for r in x)} of all; "
              f"median skipped {np.median([r['skipped'] for r in x]):.0f}; median error {np.median([r['error'] for r in x]):.1f} K")
