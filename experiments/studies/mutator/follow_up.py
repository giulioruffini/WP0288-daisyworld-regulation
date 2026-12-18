"""Two follow-ups to pilot.py (heritable mutation size).

  controls   the same cycles with the mutation size fixed at the paper's 0.008: does letting the
             size evolve change how well the planet regulates?
  switch     the regime changes twice within a run: does the mutation size follow it?
             A: cycles of 20 lifetimes, then steady light, then the cycles again
             B: cycles of 3 lifetimes, then 20 lifetimes, then 3 lifetimes again
             (600 lifetimes each; the amplitude rises over the first 360 lifetimes only)

    python3 follow_up.py controls OUT.csv
    python3 follow_up.py switch OUT.csv
Exploratory, 12 runs per condition, same rules as pilot.py.
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pilot
from pilot import sw, N, D, L0, TOPT, START, LOW, HIGH, COPY, RISE

SEGMENT = 6000
SWITCHES = {"A: 20 lifetimes, steady, 20 lifetimes": (200, 0, 200), "B: 3 lifetimes, 20 lifetimes, 3 lifetimes": (30, 200, 30)}


def follow(job):
    name, periods, seed = job
    rng = np.random.default_rng([2026, 1218, 6, *periods, seed])
    a, m = np.full(N, sw.OPT), np.full(N, START)
    t = np.arange(SEGMENT * len(periods))
    period = np.repeat(periods, SEGMENT)
    wave = np.where(period > 0, np.sin(2 * np.pi * t / np.maximum(period, 1)), 0.)
    light = L0 + .63 * np.minimum(1., t / RISE) * wave
    course, temps, done = [], np.empty(len(t)), np.empty(len(t), bool)
    for j in range(len(t)):
        if j % 500 == 0:
            course.append(float(np.exp(np.log(m).mean())))
        A = a.mean()
        T = (sw.S * light[j] * (1 - A) / sw.SIG) ** .25
        temps[j] = T
        w = np.maximum(0., 1 - sw.K * (T + sw.Q * (A - a) - TOPT) ** 2)
        total = w.sum()
        done[j] = total >= 1e-9
        if not done[j]:
            continue
        deaths = rng.choice(N, D, replace=False)
        parents = rng.choice(N, D, p=w / total)
        a[deaths] = np.clip(a[parents] + rng.normal(0, 1, D) * m[parents], 0, 1)
        m[deaths] = np.clip(m[parents] * np.exp(COPY * rng.normal(0, 1, D)), LOW, HIGH)
    course.append(float(np.exp(np.log(m).mean())))
    row = dict(condition=name, seed=seed, course=" ".join(f"{x:.4f}" for x in course))
    for k in range(len(periods)):
        s = slice(k * SEGMENT + SEGMENT // 2, (k + 1) * SEGMENT)
        row[f"error{k+1}"] = float(np.sqrt(np.mean((temps[s] - TOPT) ** 2)))
        row[f"skipped{k+1}"] = int((~done[k * SEGMENT:(k + 1) * SEGMENT]).sum())
    return row


def main():
    kind, out = sys.argv[1], Path(sys.argv[2])
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(4) as pool:
        if kind == "controls":
            conditions = [(f"{p/10:g} lifetimes", p, .63, False) for p in (15, 30, 60, 100, 200, 400, 1000, 4000)]
            rows = list(pool.map(pilot.run, [(*c, s) for c in conditions for s in pilot.SEEDS], chunksize=2))
        else:
            rows = list(pool.map(follow, [(n, p, s) for n, p in SWITCHES.items() for s in pilot.SEEDS], chunksize=2))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if kind == "controls":
        evolved = {r["condition"]: [] for r in csv.DictReader(open(Path(__file__).with_name("pilot.csv")))}
        for r in csv.DictReader(open(Path(__file__).with_name("pilot.csv"))):
            evolved[r["condition"]].append(r)
        print(f"{'cycle':>15s} | fixed 0.008: error  spread  two groups  skipped | evolving: size   error  spread  two groups  skipped")
        for name in dict.fromkeys(r["condition"] for r in rows):
            x, e = [r for r in rows if r["condition"] == name], evolved[name]
            med = lambda rs, k: float(np.median([float(r[k]) for r in rs]))
            print(f"{name:>15s} | {med(x,'error'):>17.1f} {med(x,'spread'):>7.2f} {sum(int(r['split']) for r in x):>8d}/12 {med(x,'skipped'):>8.0f} | "
                  f"{med(e,'mutation'):>14.4f} {med(e,'error'):>7.1f} {med(e,'spread'):>7.2f} {sum(int(r['split']) for r in e):>8d}/12 {med(e,'skipped'):>8.0f}")
    else:
        for name in SWITCHES:
            x = [r for r in rows if r["condition"] == name]
            c = np.median(np.array([[float(v) for v in r["course"].split()] for r in x]), axis=0)
            print(name)
            print("  mutation size every 100 lifetimes:", " ".join(f"{v:.4f}" for v in c[::2]))
            print("  error in the second half of each regime (K):", [round(float(np.median([r[f'error{k}'] for r in x])), 1) for k in (1, 2, 3)],
                  " skipped:", [int(np.median([r[f'skipped{k}'] for r in x])) for k in (1, 2, 3)])


if __name__ == "__main__":
    main()
