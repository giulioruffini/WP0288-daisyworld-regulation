"""Give each pair of histories the same number of visits to the same levels."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import csv
import hashlib
import sys

import numpy as np
from excursions import HERE, sw

sys.path.insert(0, str(HERE.parent / "level_counts"))
from verify import independent_counts


def run(job):
    visits, m, seed = job
    # In a complete block each of the three targets is visited exactly once.
    order = np.random.default_rng([288, 171217, 3, 840, seed])
    visits_list = np.concatenate([order.permutation(3) for _ in range(visits // 3)])
    targets = visits_list.astype(float) - 1
    levels = np.empty((visits, 3 + m))
    levels[:, :3] = targets[:, None]
    for j in range(visits - 1):
        levels[j, 3:] = np.linspace(targets[j], targets[j + 1], m + 2)[1:-1]
    # The original run ends during transit to the next randomly drawn target.
    next_target = order.permutation(3)[0] - 1
    levels[-1, 3:] = np.linspace(targets[-1], next_target, m + 2)[1:-1]
    size = levels.size
    ramp = size * 3 // 10
    late = size * 24 // 100
    power = levels.ravel() * np.clip(np.arange(size) / ramp, 0, 1)
    light = sw.L0 * (1.54**0.5)**power
    pop = np.full(sw.N, sw.OPT)
    hist = np.empty((late, 40), np.uint16)
    means = np.empty(late)
    sampler = np.random.default_rng([288, 171217, 3, 841, seed])
    skipped = 0
    for i, L in enumerate(light):
        if i >= size - late:
            hist[i + late - size] = np.histogram(pop, 40, (0., 1.))[0]
            means[i + late - size] = pop.mean()
        if sw.update(pop, L, sampler, True) is None:
            skipped += 1
    counts = independent_counts(hist)
    return dict(seed=seed, visits=visits, move=m, hold=3, spread=1.54,
                updates=size, ramp=ramp, late=late, missed=skipped,
                usual=int(np.bincount(counts).argmax()), time3=int((counts == 3).sum()),
                sequence=hashlib.sha256(visits_list[:750].tobytes()).hexdigest(),
                digest=hashlib.sha256(hist.tobytes() + means.tobytes()).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    jobs = product((750, 1200), (2, 5), range(1001, 1049))
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("x", newline="") as fp:
        for i, row in enumerate(pool.map(run, jobs)):
            if not i:
                writer = csv.DictWriter(fp, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            if (i + 1) % 48 == 0:
                fp.flush()
                print(i + 1, "histories", flush=True)
