"""Check the dependence on inheritance, clipping, reflection and bounds on mutation size."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pilot
from pilot import sw, N, D, L0, TOPT, START, COPY, RISE, STEPS

CUT = 0.02
LIGHTS = (("20 lifetimes", 0., 200, .63), ("3 + 20 lifetimes", .315, 200, .315))
VERSIONS = (("linked", True, .001, .2, "clip"), ("unlinked", False, .001, .2, "clip"), ("wide", True, .0005, .4, "clip"),
            ("reflect", True, .001, .2, "reflect"), ("wide+reflect", True, .0005, .4, "reflect"))


def bound(x, mode):
    if mode == "clip":
        return np.clip(x, 0, 1)
    y = np.abs(x) % 2
    return np.where(y > 1, 2 - y, y)


def score(m, low, high):
    x = (np.log(m) - np.log(low)) / (np.log(high) - np.log(low))
    return float(sw.distribution(np.clip(x, 0, 1))[0])


def run(job, *, observe=None):
    light_name, af, ps, as_, version, linked, low, high, mode, seed = job
    rng = np.random.default_rng([2026, 1218, 8, int(1000 * af), ps, seed])         # the same stream for every version
    a, m = np.full(N, sw.OPT), np.full(N, START)
    t = np.arange(STEPS)
    light = L0 + np.minimum(1., t / RISE) * (af * np.sin(2 * np.pi * t / 30) + as_ * np.sin(2 * np.pi * t / ps))
    marks = {STEPS - 3 * ps + round(k * ps / 8): k for k in range(24)}
    scores, shares, temps, skipped, kept = [], [], np.empty(STEPS), 0, {}
    for j in range(STEPS):
        if observe is not None:
            observe(j, a, m)  # Adults before replacement. The observer consumes no random draws.
        if j in marks:
            scores.append(score(m, low, high))
            shares.append(float(np.mean(m > CUT)))
            if seed == 0 and marks[j] >= 16 and marks[j] % 2 == 0:
                kept[f"{light_name}/{version}/{(marks[j] - 16) // 2}"] = np.stack([a, m]).astype(np.float32)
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
        shade = bound(a[parents] + rng.normal(0, 1, D) * m[parents], mode)
        source = parents if linked else rng.integers(0, N, D)
        size = np.clip(m[source] * np.exp(COPY * rng.normal(0, 1, D)), low, high)
        a[deaths], m[deaths] = shade, size
    big = m > CUT
    med = lambda x: float(np.median(x)) if len(x) else float("nan")
    row = dict(light=light_name, version=version, seed=seed, split_all=int(min(scores) > .35), split_any=int(max(scores) > .35),
               split_dates=int(sum(s > .35 for s in scores)), share_min=min(shares), share_max=max(shares),
               small=med(m[~big]), large=med(m[big]), geometric=float(np.exp(np.log(m).mean())),
               small_extreme=float(np.mean((a[~big] < .3) | (a[~big] > .8))) if (~big).any() else float("nan"),
               large_extreme=float(np.mean((a[big] < .3) | (a[big] > .8))) if big.any() else float("nan"),
               at_edges=float(np.mean((a == 0) | (a == 1))), skipped=skipped,
               error=float(np.sqrt(np.mean((temps[-3 * ps:] - TOPT) ** 2))))
    return row, kept


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    jobs = [(*l, *v, s) for l in LIGHTS for v in VERSIONS for s in pilot.SEEDS]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(run, jobs, chunksize=2))
    rows = [r for r, _ in results]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out.with_suffix(".npz"), **{k: v for _, kept in results for k, v in kept.items()})
    print("12 runs per condition; 'two sizes' counts runs that pass the split criterion at all 24 dates (and at any date)")
    print(f"{'light':>17s} {'version':>13s} {'two sizes':>12s} {'large share':>12s} {'small':>7s} {'large':>7s} {'geometric':>9s} "
          f"{'extreme: small':>14s} {'large':>6s} {'at 0 or 1':>9s} {'error':>6s} {'no skip':>7s}")
    for lname, *_ in LIGHTS:
        for vname, *_ in VERSIONS:
            x = [r for r in rows if (r["light"], r["version"]) == (lname, vname)]
            med = lambda k: float(np.nanmedian([r[k] for r in x]))
            print(f"{lname:>17s} {vname:>13s} {sum(r['split_all'] for r in x):>5d} ({sum(r['split_any'] for r in x):>2d})/12 "
                  f"{100*med('share_min'):>5.0f}-{100*med('share_max'):<3.0f}%  {med('small'):>7.4f} {med('large'):>7.3f} {med('geometric'):>9.4f} "
                  f"{100*med('small_extreme'):>13.0f}% {100*med('large_extreme'):>5.0f}% {100*med('at_edges'):>8.1f}% {med('error'):>5.1f}K "
                  f"{sum(r['skipped'] == 0 for r in x):>4d}/12")


if __name__ == "__main__":
    main()
