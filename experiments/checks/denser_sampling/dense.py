"""Reproduce the additional time points, separations and founder comparisons."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[3] / "src" / "daisyworld"
sys.path.insert(0, str(CODE))
import contrast  # noqa: E402
import phase  # noqa: E402
import rechallenge  # noqa: E402
from switch import AMP, LENGTH, MUT, write_csv  # noqa: E402

DATA = CODE / "data" / "gray"
WORKERS = 4
FACTORS = tuple(sorted(set(np.round(np.arange(0, 1.0001, .05), 3)) | {.875}))
TIMES = tuple(sorted({0, 3, 10, 30, 450, *range(60, 1801, 60), LENGTH}))     # 450 is one of the paper's times
PERIODS = tuple(int(p) for p in sorted(set(np.round(np.geomspace(26, 4000, 20)).astype(int))))
STARTS = 24


def dense_comparison(job):
    contrast.FACTORS = FACTORS          # set in the worker: the paper's function reads it at call time
    return contrast.comparison(job)


def dense_trial(job):
    rechallenge.TIMES = TIMES
    return rechallenge.trial(job)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("separation", "rechallenge", "founders"):
        sys.exit(__doc__)
    out = Path(sys.argv[2])
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(WORKERS) as pool:
        if sys.argv[1] == "separation":
            rows = [r for group in pool.map(dense_comparison, rechallenge.jobs(DATA)) for r in group]
            write_csv(out, rows)
            for f in FACTORS:
                x = [r for r in rows if r["scale"] == f]
                print(f"{f:5.3f}  {len(x)} populations  one cycle {sum(r['one_season'] for r in x):3d}  18 cycles {sum(r['complete'] for r in x):3d}")
        elif sys.argv[1] == "rechallenge":
            rows = [r for result in pool.map(dense_trial, rechallenge.jobs(DATA)) for r in result]
            write_csv(out, rows)
            for t in TIMES:
                x = [r for r in rows if r["generation"] == t and r["arm"] == "constant" and r["matched"] == 0]
                print(f"{t:5d}  two peaks {sum(r['split'] for r in x):3d}  survive 18 cycles {sum(r['complete'] for r in x):3d}")
        else:
            tasks = [(p, AMP, MUT, i, g) for g in ("gray", "two") for p in PERIODS for i in range(STARTS)]
            scores = list(pool.map(phase.simulate, tasks, chunksize=4))
            arr = np.array([np.nan if s is None else s for s in scores]).reshape(2, len(PERIODS), STARTS)
            np.savez(out, pers=np.array(PERIODS), gray=arr[0], two=arr[1])
            for j, p in enumerate(PERIODS):
                print(f"{p:5d} updates  near gray {np.nanmean(arr[0, j]):.2f} ({int(np.isnan(arr[0, j]).sum())} stopped)  "
                      f"two groups {np.nanmean(arr[1, j]):.2f} ({int(np.isnan(arr[1, j]).sum())} stopped)")


if __name__ == "__main__":
    main()
