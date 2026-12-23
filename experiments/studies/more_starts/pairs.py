"""The paired test of Figure 5A,B on ten times more pairs.

Figure 5A,B compares 83 populations raised with cycles with controls of the same age that received
the same random fluctuations of light without the sinusoid. Here the same test (imported from
../learning_curve/curve.py, which reproduces the archive to rounding) is applied to the 852
further starts that complete the gradual increase (seeds 107 to 1106, from survival.csv).

    python3 pairs.py survival.csv OUT.csv      # about four minutes on three cores
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "learning_curve"))
import curve  # noqa: E402
from curve import starting, sw  # noqa: E402


def pair(seed):
    row = dict(seed=seed)
    for arm, amplitude in (("cycles", sw.AMP), ("control", 0.)):
        a, levels, rng = starting(seed, "gradual", amplitude=amplitude)
        for level in levels:
            if sw.update(a, level, rng, True) is None:
                return None
        result, spread = curve.paired(a, seed)
        if result is None:
            return dict(seed=seed, unprepared=arm)     # no eligible parent at mean light after the last cycle
        row.update({f"{arm}_changed": result["changed"], f"{arm}_steady": result["steady"], f"{arm}_spread": spread})
    return row


def main():
    seeds = [int(r["seed"]) for r in csv.DictReader(open(sys.argv[1]))
             if r["history"] == "gradual" and r["complete"] == "1"]
    out = Path(sys.argv[2])
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(3) as pool:
        results = [r for r in pool.map(pair, seeds, chunksize=10) if r is not None]
    rows = [r for r in results if "unprepared" not in r]
    print(len(results) - len(rows), "of", len(results), "pairs could not be prepared for the test:",
          sorted(r["seed"] for r in results if "unprepared" in r)[:12])
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for lo, hi, label in ((7, 107, "the paper's pairs"), (107, 1107, "new pairs")):
        x = [r for r in rows if lo <= r["seed"] < hi]
        q = lambda k: np.percentile([r[k] for r in x], (10, 50, 90)).round(2)
        print(f"{label}: {len(x)}")
        print("  after a change in light   with cycles", q("cycles_changed"), " without", q("control_changed"),
              " with cycles smaller in", sum(r["cycles_changed"] < r["control_changed"] for r in x))
        print("  at unchanged light        with cycles", q("cycles_steady"), " without", q("control_steady"),
              " control smaller in", sum(r["control_steady"] < r["cycles_steady"] for r in x))


if __name__ == "__main__":
    main()
