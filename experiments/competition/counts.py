"""Count concurrent groups as in S2.5. Recheck all times with three resolutions."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import sys
import numpy as np
from exposure import ROOT, NSEED, FREQUENCIES, BLOCK, TAIL, sequence, s

sys.path.insert(0, str(ROOT.parent / "checks" / "dwell_states"))
import study


def count(a, bins):
    """Implement the S2.5 peak test using integer counts, and compare with its original code."""
    hist = np.histogram(a, bins=bins, range=(0., 1.))[0]
    h = np.pad(hist, 1, mode="edge")
    y = h[:-2] + 2 * hist + h[2:]
    peaks = [i for i in range(bins) if 20*y[i] > y.max()
             and (i == 0 or y[i] > y[i-1]) and (i == bins-1 or y[i] >= y[i+1])]
    j = 0
    while j + 1 < len(peaks):
        l, r = peaks[j:j+2]
        if 20*y[l:r+1].min() > 13*min(y[l], y[r]):
            del peaks[j + int(y[r] <= y[l])]
            j = max(j - 1, 0)
        else:
            j += 1
    cuts = [l + 1 + np.argmin(y[l:r+1]) for l, r in zip(peaks, peaks[1:])]
    answer = sum(m.sum() >= .03 * s.N for m in np.split(hist, cuts))
    assert answer == len(study.present(hist))
    return answer


def tally(job):
    freq, seed = job
    a = np.full(s.N, s.OPT)
    rng = np.random.default_rng([288, 290, BLOCK, seed])
    light = sequence(freq)
    result = []
    for period in (1, 2):
        levels = light if period == 1 else np.tile(light[-BLOCK:], len(light)//BLOCK)
        counts = {n: [] for n in (30, 40, 60)}
        for t, L in enumerate(levels):
            if t >= len(levels) - TAIL * BLOCK:
                for n in counts:
                    counts[n].append(count(a, n))
            if s.update(a, L, rng, True) is None:
                raise RuntimeError(f"No parent for {job} at {period} {t}")
        for n, sample in counts.items():
            hist = np.bincount(sample, minlength=5)
            assert not hist[0] and hist.sum() == BLOCK * TAIL
            result.append(dict(cycles=freq, seed=seed, end=period*len(levels), bins=n,
                               one=hist[1], two=hist[2], three=hist[3], more=sum(hist[4:]),
                               usual=int(hist.argmax())))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for part in pool.map(tally, [(f, i) for f in FREQUENCIES for i in range(NSEED)])
                for r in part]
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for f in FREQUENCIES:
        for end in sorted(set(x["end"] for x in rows)):
            for bins in (30,40,60):
                group = [d for d in rows if (d["cycles"], d["end"], d["bins"]) == (f,end,bins)]
                totals = np.array([[d[k] for k in ("one","two","three","more")] for d in group])
                print(f, end, bins, "mode counts", np.bincount([d["usual"] for d in group]),
                      "median fractions", np.median(totals, axis=0).round(2) / (BLOCK * TAIL))
