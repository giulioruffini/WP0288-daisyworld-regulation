"""Compare distributions of mutation size under single and superposed cycles."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pilot
from pilot import sw, N, D, L0, TOPT, START, LOW, HIGH, COPY, RISE, STEPS

CUT = 0.02
SINGLE = [("3 lifetimes, swing 29%", 30, .36, 0, 0.), ("3 lifetimes", 30, .63, 0, 0.), ("6 lifetimes", 60, .63, 0, 0.),
          ("10 lifetimes", 100, .63, 0, 0.), ("20 lifetimes", 200, .63, 0, 0.), ("40 lifetimes", 400, .63, 0, 0.),
          ("100 lifetimes", 1000, .63, 0, 0.)]
HYBRID = [(f"3 + {ps // 10} lifetimes, {round(100 * af / L0)}% + {round(100 * as_ / L0)}%", 30, af, ps, as_)
          for ps in (200, 400, 1000) for af, as_ in ((.45, .18), (.315, .315), (.18, .45))]


def score(m):
    x = (np.log(m) - np.log(LOW)) / (np.log(HIGH) - np.log(LOW))
    return float(sw.distribution(np.clip(x, 0, 1))[0])


def run(job):
    name, pf, af, ps, as_, seed = job
    rng = np.random.default_rng([2026, 1218, 7, pf, int(1000 * af), ps, int(1000 * as_), seed])
    a, m = np.full(N, sw.OPT), np.full(N, START)
    t = np.arange(STEPS)
    wave = af * np.sin(2 * np.pi * t / pf) + (as_ * np.sin(2 * np.pi * t / ps) if ps else 0.)
    light = L0 + np.minimum(1., t / RISE) * wave
    slow = ps or pf
    marks = {STEPS - slow + round(k * slow / 8): k for k in range(8)}
    shares, temps, skipped = [], np.empty(STEPS), 0
    for j in range(STEPS):
        if j in marks:
            shares.append(float(np.mean(m > CUT)))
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
        a[deaths] = np.clip(a[parents] + rng.normal(0, 1, D) * m[parents], 0, 1)
        m[deaths] = np.clip(m[parents] * np.exp(COPY * rng.normal(0, 1, D)), LOW, HIGH)
    big = m > CUT
    tail = max(2 * slow, 2000)
    stat = lambda x, f: float(f(x)) if len(x) else float("nan")
    row = dict(condition=name, seed=seed, split_size=score(m), split_shade=float(sw.distribution(a)[0]), large=float(big.mean()),
               small_size=stat(m[~big], np.median), large_size=stat(m[big], np.median),
               small_extreme=stat((a[~big] < .3) | (a[~big] > .8), np.mean), large_extreme=stat((a[big] < .3) | (a[big] > .8), np.mean),
               small_spread=stat(a[~big], np.std), large_spread=stat(a[big], np.std),
               share_min=min(shares), share_max=max(shares), skipped=skipped,
               error=float(np.sqrt(np.mean((temps[-tail:] - TOPT) ** 2))))
    return row, (a.astype(np.float32), m.astype(np.float32)) if seed == 0 else None


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    conditions = SINGLE + HYBRID
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(run, [(*c, s) for c in conditions for s in pilot.SEEDS], chunksize=2))
    rows = [r for r, _ in results]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keep = {}
    for (r, pop) in results:
        if pop is not None:
            keep[r["condition"] + "/a"], keep[r["condition"] + "/m"] = pop
    np.savez_compressed(out.with_suffix(".npz"), **keep)
    print("12 runs per condition; medians. 'two sizes' counts runs whose mutation sizes pass the paper's split criterion.")
    print(f"{'light':>32s} {'two sizes':>9s} {'two shades':>10s} {'large share':>11s} {'(over a cycle)':>15s} {'small':>7s} {'large':>7s} "
          f"{'extreme shades: small':>21s} {'large':>6s} {'error':>6s} {'skipped':>7s}")
    for name, *_ in conditions:
        x = [r for r in rows if r["condition"] == name]
        med = lambda k: float(np.nanmedian([r[k] for r in x]))
        print(f"{name:>32s} {sum(r['split_size'] > .35 for r in x):>6d}/12 {sum(r['split_shade'] > .35 for r in x):>7d}/12 {100*med('large'):>10.0f}% "
              f"{100*med('share_min'):>6.0f}-{100*med('share_max'):<3.0f}%     {med('small_size'):>7.4f} {med('large_size'):>7.3f} "
              f"{100*med('small_extreme'):>20.0f}% {100*med('large_extreme'):>5.0f}% {med('error'):>5.1f}K {med('skipped'):>7.0f}")


if __name__ == "__main__":
    main()
