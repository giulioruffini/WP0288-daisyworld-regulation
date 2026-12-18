"""Around the condition of four.py that gave four classes: a local scan with a stricter score.

Light: L0 + ramp * (f sin(2 pi t / 30) + s sin(2 pi t / 200)), shades reflected, heritable
mutation size, 12 runs per condition. At 24 dates over the last three slow cycles a run counts
as having four classes when (a) each of the four cells (albedo below 0.4 or above 0.6, size
below or above 0.02) holds at least 5% of the daisies and (b) within the dark daisies and within
the light daisies the logarithm of the size passes the paper's split criterion.

    python3 four_detail.py OUT.csv      # about two minutes; keeps the first run of each condition in OUT.npz
Exploratory.
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import robust
from pilot import sw, N, D, L0, TOPT, START, LOW, HIGH, COPY, RISE, STEPS

CUT, P = 0.02, 200
CONDITIONS = [(f, s) for f in (.504, .54, .58) for s in (.14, .18, .22)]
SEEDS = range(12)


def run(job, *, observe=None):
    f, s, seed = job[:3]
    keep = job[3] if len(job) > 3 else seed == 0
    rng = np.random.default_rng([2026, 1218, 11, int(1000 * f), int(1000 * s), seed])
    a, m = np.full(N, sw.OPT), np.full(N, START)
    t = np.arange(STEPS)
    light = L0 + np.minimum(1., t / RISE) * (f * np.sin(2 * np.pi * t / 30) + s * np.sin(2 * np.pi * t / P))
    marks = {STEPS - 3 * P + round(k * P / 8): k for k in range(24)}
    ok_cells, ok_split, shares, temps, skipped, kept = [], [], [], np.empty(STEPS), 0, {}
    for j in range(STEPS):
        if observe is not None:
            observe(j, a, m)  # Adults before replacement. The observer consumes no random draws.
        if j in marks:
            big, dark, lite = m > CUT, a < .4, a > .6
            cell = [np.mean(dark & ~big), np.mean(lite & ~big), np.mean(dark & big), np.mean(lite & big)]
            shares.append(cell)
            ok_cells.append(min(cell) >= .05)
            ok_split.append(all(group.sum() > 200 and robust.score(m[group], LOW, HIGH) > .35 for group in (dark, lite)))
            k = marks[j]
            if keep and k >= 16 and k % 2 == 0:
                kept[f"{round(100*f/L0)}+{round(100*s/L0)}/{(k - 16) // 2}"] = np.stack([a, m]).astype(np.float32)
        A = a.mean()
        T = (sw.S * light[j] * (1 - A) / sw.SIG) ** .25
        temps[j] = T
        w = np.maximum(0., 1 - sw.K * (T + sw.Q * (A - a) - TOPT) ** 2)
        total = w.sum()
        if total < 1e-9:
            skipped += 1
            continue
        deaths = rng.choice(N, D, replace=False)
        parents = rng.choice(N, D, p=w / total)
        a[deaths] = robust.bound(a[parents] + rng.normal(0, 1, D) * m[parents], "reflect")
        m[deaths] = np.clip(m[parents] * np.exp(COPY * rng.normal(0, 1, D)), LOW, HIGH)
    both = np.array(ok_cells) & np.array(ok_split)
    mean = np.mean(shares, axis=0)
    big = m > CUT
    row = dict(fast=round(100 * f / L0), slow=round(100 * s / L0), seed=seed, dates_cells=int(sum(ok_cells)), dates_split=int(sum(ok_split)),
               dates_both=int(both.sum()), four=int(both.all()), dark_small=float(mean[0]), light_small=float(mean[1]),
               dark_large=float(mean[2]), light_large=float(mean[3]),
               small=float(np.median(m[~big])), large=float(np.median(m[big])) if big.any() else float("nan"), skipped=skipped,
               error=float(np.sqrt(np.mean((temps[-3 * P:] - TOPT) ** 2))))
    return row, kept


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(run, [(*c, s) for c in CONDITIONS for s in SEEDS], chunksize=2))
    rows = [r for r, _ in results]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out.with_suffix(".npz"), **{k: v for _, kept in results for k, v in kept.items()})
    print("12 runs per condition; 'four at all dates' counts runs with four classes at each of the 24 dates; 'dates' is the median number of dates with four classes")
    print(f"{'fast':>5s} {'slow':>5s} {'four at all dates':>18s} {'dates':>6s} {'dark small':>11s} {'light small':>12s} {'dark large':>11s} {'light large':>12s} {'sizes':>14s} {'error':>6s} {'no skip':>8s}")
    for c in dict.fromkeys((r["fast"], r["slow"]) for r in rows):
        x = [r for r in rows if (r["fast"], r["slow"]) == c]
        med = lambda k: float(np.nanmedian([r[k] for r in x]))
        print(f"{c[0]:>4d}% {c[1]:>4d}% {sum(r['four'] for r in x):>15d}/12 {med('dates_both'):>6.0f} {100*med('dark_small'):>10.0f}% {100*med('light_small'):>11.0f}% "
              f"{100*med('dark_large'):>10.0f}% {100*med('light_large'):>11.0f}% {med('small'):>7.4f}/{med('large'):.3f} {med('error'):>5.1f}K {sum(r['skipped'] == 0 for r in x):>5d}/12")


if __name__ == "__main__":
    main()
