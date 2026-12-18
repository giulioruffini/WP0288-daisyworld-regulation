"""Control for robust.py: the two kinds of light with the mutation size fixed at the paper's 0.008.

    python3 hybrid_fixed.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pilot
import robust
from pilot import sw, N, D, L0, TOPT, RISE, STEPS


def run(job):
    name, af, ps, as_, mode, seed = job
    rng = np.random.default_rng([2026, 1218, 8, int(1000 * af), ps, seed])
    a = np.full(N, sw.OPT)
    t = np.arange(STEPS)
    light = L0 + np.minimum(1., t / RISE) * (af * np.sin(2 * np.pi * t / 30) + as_ * np.sin(2 * np.pi * t / ps))
    temps, skipped = np.empty(STEPS), 0
    for j in range(STEPS):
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
        a[deaths] = robust.bound(a[parents] + rng.normal(0, sw.MUT, D), mode)
    gray = (sw.S * light[-3 * ps:] * (1 - sw.OPT) / sw.SIG) ** .25
    rms = lambda x: float(np.sqrt(np.mean((x - TOPT) ** 2)))
    return name, mode, rms(temps[-3 * ps:]), rms(gray), skipped, float(sw.distribution(a)[0] > .35), float(a.std())


if __name__ == "__main__":
    jobs = [(*l, mode, s) for l in robust.LIGHTS for mode in ("clip", "reflect") for s in pilot.SEEDS]
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(run, jobs, chunksize=2))
    for name, *_ in robust.LIGHTS:
        for mode in ("clip", "reflect"):
            x = [o for o in out if o[0] == name and o[1] == mode]
            print(f"{name:>17s} {mode:>8s}: error {np.median([o[2] for o in x]):.1f} K (fixed gray {np.median([o[3] for o in x]):.1f} K), "
                  f"runs without a skipped update {sum(o[4] == 0 for o in x)}/12, two shade groups {int(sum(o[5] for o in x))}/12, spread {np.median([o[6] for o in x]):.2f}")
