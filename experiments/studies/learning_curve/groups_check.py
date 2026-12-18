"""Is the error at unchanged light the distance between gray and the midpoint of the two groups?

For the first 20 completed histories, at cycles 26 and 46: mean shade of the daisies below and
above albedo 0.5 after the test's preparation, their midpoint, and q (A0 - midpoint), beside the
measured errors in curve.csv. A check of one explanation on a subsample, not a result.

    python3 groups_check.py curve.csv
"""
import csv
import sys

import numpy as np

import curve
from curve import match_mean, starting, sw

rows = {(int(r["seed"]), float(r["lifetimes"])): r for r in csv.DictReader(open(sys.argv[1]))
        if r["arm"] == "cycles" and r["phase"] == "exposure"}
seeds = sorted({s for s, _ in rows})[:20]
out = []
for seed in seeds:
    a, levels, rng = starting(seed, "gradual")
    for j, level in enumerate(levels):
        sw.update(a, level, rng, True)
        c = (j + 1) / 30
        if c in (26, 46):
            b = a.copy()
            r = np.random.default_rng([288, seed, 202])
            for _ in range(3):
                sw.update(b, sw.L0, r, True)
            x, _ = match_mean(b)
            d, l = x[x < .5].mean(), x[x >= .5].mean()
            m = rows[(seed, c * 3.0)]
            out.append((seed, c, d, l, (x >= .5).mean(), (d + l) / 2, sw.Q * (sw.OPT - (d + l) / 2),
                        float(m["paired_steady"]), float(m["paired_changed"])))
o = np.array(out)
for c in (26, 46):
    s = o[o[:, 1] == c]
    print(f"cycle {c}: {len(s)} populations; median dark group {np.median(s[:,2]):.3f}, light group {np.median(s[:,3]):.3f}, "
          f"share light {np.median(s[:,4]):.2f}, midpoint {np.median(s[:,5]):.3f}; q(A0 - midpoint) {np.median(s[:,6]):.2f} K; "
          f"measured at unchanged light {np.median(s[:,7]):.2f} K, after a change {np.median(s[:,8]):.2f} K; "
          f"correlation of the two across populations {np.corrcoef(s[:,6], s[:,7])[0,1]:.2f}")
