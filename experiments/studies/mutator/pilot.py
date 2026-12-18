"""Simulate an inherited standard deviation for the change in albedo at birth."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "daisyworld"))
import switch as sw  # noqa: E402

N, D, L0, TOPT = sw.N, sw.D, sw.L0, sw.TOPT
STEPS, RISE, COPY = 12_000, 3_600, 0.05
LOW, HIGH, START = 0.001, 0.2, 0.008
CONDITIONS = ([("steady", 0, 0., True), ("steady, neutral", 0, 0., False)]
              + [(f"{p/10:g} lifetimes", p, .63, True) for p in (15, 30, 60, 100, 200, 400, 1000, 4000)]
              + [("3 lifetimes, neutral", 30, .63, False), ("1.5 lifetimes, swing 29%", 15, .36, True),
                 ("3 lifetimes, swing 29%", 30, .36, True)])
SEEDS = range(12)


def run(job):
    name, period, amp, used, seed = job
    rng = np.random.default_rng([2026, 1218, 5, period, int(1000 * amp), int(used), seed])
    a = np.full(N, sw.OPT)
    m = np.full(N, START)
    t = np.arange(STEPS)
    light = L0 + (amp * np.minimum(1., t / RISE) * np.sin(2 * np.pi * t / period) if period else 0.)
    light = np.broadcast_to(light, (STEPS,))
    temps, skipped, course = np.empty(STEPS), 0, []
    for j in range(STEPS):
        if j % 2000 == 0:
            course.append(float(np.exp(np.log(m).mean())))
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
        size = m[parents] if used else START
        a[deaths] = np.clip(a[parents] + rng.normal(0, 1, D) * size, 0, 1)
        m[deaths] = np.clip(m[parents] * np.exp(COPY * rng.normal(0, 1, D)), LOW, HIGH)
    tail = max(2 * period, 2000)
    q = np.percentile(m, (10, 50, 90))
    return dict(condition=name, seed=seed, mutation=float(np.exp(np.log(m).mean())), low=float(q[0]), median=float(q[1]),
                high=float(q[2]), spread=float(a.std()), split=int(sw.distribution(a)[0] > .35), skipped=skipped,
                error=float(np.sqrt(np.mean((temps[-tail:] - TOPT) ** 2))),
                gray=float(np.sqrt(np.mean(((sw.S * light[-tail:] * (1 - sw.OPT) / sw.SIG) ** .25 - TOPT) ** 2))),
                course=" ".join(f"{x:.4f}" for x in course))


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    jobs = [(*c, s) for c in CONDITIONS for s in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs, chunksize=2))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(SEEDS)} runs per condition; mutation size is the geometric mean over the daisies at the end, median over runs (founders: {START})")
    print(f"{'cycle':>26s} {'mutation size':>14s} {'range over runs':>17s} {'spread':>7s} {'two groups':>11s} {'skipped':>8s} {'error':>7s} {'gray':>6s}")
    for name, *_ in CONDITIONS:
        x = [r for r in rows if r["condition"] == name]
        g = np.array([r["mutation"] for r in x])
        med = lambda k: float(np.median([r[k] for r in x]))
        print(f"{name:>26s} {np.median(g):>14.4f} {g.min():>8.4f}-{g.max():.4f} {med('spread'):>7.2f} {sum(r['split'] for r in x):>8d}/{len(x)} "
              f"{med('skipped'):>8.0f} {med('error'):>6.1f}K {med('gray'):>5.1f}K")


if __name__ == "__main__":
    main()
