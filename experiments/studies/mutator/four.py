"""Count combinations of albedo class and mutation size under two superposed cycles."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import robust
from pilot import sw, N, D, L0, TOPT, START, LOW, HIGH, COPY, RISE, STEPS

CUT = 0.02
CONDITIONS = ([("added", f, s, p) for f in (.54, .63) for s in (.09, .18, .27) for p in (200, 400, 1000)]
              + [("modulated", f, s, p) for f, s in ((.504, .126), (.504, .252), (.63, .19)) for p in (200, 400, 1000)])
SEEDS = range(6)


def run(job):
    kind, f, s, p, seed = job
    rng = np.random.default_rng([2026, 1218, 10, kind == "added", int(1000 * f), int(1000 * s), p, seed])
    a, m = np.full(N, sw.OPT), np.full(N, START)
    t = np.arange(STEPS)
    fast, slow = np.sin(2 * np.pi * t / 30), np.sin(2 * np.pi * t / p)
    wave = f * fast + s * slow if kind == "added" else (f + s * slow) * fast
    light = np.maximum(L0 + np.minimum(1., t / RISE) * wave, .05)
    marks = {STEPS - 3 * p + round(k * p / 8) for k in range(24)}
    cells, temps, skipped = [], np.empty(STEPS), 0
    for j in range(STEPS):
        if j in marks:
            big, dark, lite = m > CUT, a < .4, a > .6
            cells.append([np.mean(dark & ~big), np.mean(lite & ~big), np.mean(dark & big), np.mean(lite & big)])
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
    cells = np.array(cells)
    low, mean = cells.min(0), cells.mean(0)
    big = m > CUT
    return dict(kind=kind, fast=round(100 * f / L0), slow=round(100 * s / L0), period=p // 10, seed=seed,
                four=int(low.min() >= .05), least=float(low.min()),
                dark_small=float(mean[0]), light_small=float(mean[1]), dark_large=float(mean[2]), light_large=float(mean[3]),
                small=float(np.median(m[~big])) if (~big).any() else float("nan"),
                large=float(np.median(m[big])) if big.any() else float("nan"), skipped=skipped,
                error=float(np.sqrt(np.mean((temps[-3 * p:] - TOPT) ** 2))))


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, [(*c, s) for c in CONDITIONS for s in SEEDS], chunksize=2))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("6 runs per condition; mean share of each cell over 24 dates (%), median over runs; 'four' counts runs with every cell at 5% or more at all dates")
    print(f"{'kind':>10s} {'fast':>5s} {'slow':>5s} {'period':>7s} {'four':>5s} {'dark small':>11s} {'light small':>12s} {'dark large':>11s} {'light large':>12s} {'sizes':>14s} {'error':>6s} {'skipped':>8s}")
    for c in dict.fromkeys((r["kind"], r["fast"], r["slow"], r["period"]) for r in rows):
        x = [r for r in rows if (r["kind"], r["fast"], r["slow"], r["period"]) == c]
        med = lambda k: float(np.nanmedian([r[k] for r in x]))
        print(f"{c[0]:>10s} {c[1]:>4d}% {c[2]:>4d}% {c[3]:>7d} {sum(r['four'] for r in x):>3d}/6 {100*med('dark_small'):>10.0f}% {100*med('light_small'):>11.0f}% "
              f"{100*med('dark_large'):>10.0f}% {100*med('light_large'):>11.0f}% {med('small'):>7.4f}/{med('large'):.3f} {med('error'):>5.1f}K {med('skipped'):>8.0f}")


if __name__ == "__main__":
    main()
