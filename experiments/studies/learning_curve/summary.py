"""Summarize paired errors at each time during withdrawal and return."""
import csv
import sys

import numpy as np

rows = [r for r in csv.DictReader(open(sys.argv[1]))]
ok = [r for r in rows if r["paired_changed"] != ""]
for r in ok:
    for k in ("lifetimes", "paired_changed", "paired_steady", "spread"):
        r[k] = float(r[k])


def median(arm, key):
    times = sorted({r["lifetimes"] for r in ok if r["arm"] == arm})
    return np.array(times), np.array([np.median([r[key] for r in ok if r["arm"] == arm and r["lifetimes"] == t]) for t in times])


def halfway(t, y, lo, hi):
    """First time in [lo, hi] at which y passes halfway between y(lo) and y(hi), by linear interpolation."""
    sel = (t >= lo) & (t <= hi)
    t, y = t[sel], y[sel]
    target = (y[0] + y[-1]) / 2
    for i in range(1, len(t)):
        if (y[i - 1] - target) * (y[i] - target) <= 0 and y[i] != y[i - 1]:
            return t[i - 1] + (target - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1]), target
    return float("nan"), target


n_all = len(rows)
print(f"{len({r['seed'] for r in rows})} histories; {n_all} paired tests requested, {n_all - len(ok)} could not be prepared or completed")
for arm in ("cycles", "control"):
    t, y = median(arm, "paired_changed")
    _, s = median(arm, "paired_steady")
    _, w = median(arm, "spread")
    pick = [0, 30, 60, 90, 138, 141, 150, 162, 186, 198, 228, 258, 318, 498, 528, 558, 588, 636]
    print(f"\n{arm}: median error after a change in light / at unchanged light / spread of shades, by time in lifetimes")
    for x in pick:
        i = int(np.argmin(abs(t - x)))
        n = sum(r["arm"] == arm and r["lifetimes"] == t[i] for r in ok)
        print(f"  {t[i]:6.0f}   {y[i]:5.2f}   {s[i]:5.2f}   {w[i]:5.3f}   ({n} populations)")
t, y = median("cycles", "paired_changed")
_, s = median("cycles", "paired_steady")
_, w = median("cycles", "spread")
print()
for label, series in (("error after a change in light", y), ("error at unchanged light", s), ("spread of shades", w)):
    a, _ = halfway(t, series, 0, 138)
    b, _ = halfway(t, series, 138, 498)
    c, _ = halfway(t, series, 498, 636)
    print(f"{label:30s} halfway after {a:5.1f} lifetimes of cycles, {b - 138:5.1f} of steady light, {c - 498:5.1f} of restored cycles")
