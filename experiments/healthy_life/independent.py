"""A second implementation of the demographic extension, written from the text of
Supplement S8.2. It shares no simulation code with planet.py. Every daisy draws its
own seeds, health takes small steps within an update, and the light uses new draws.

python3 independent.py --out DIR [--workers 4]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RULES = ("both", "gray births", "no competition", "one shade")
SETTINGS = ((.29, 20, 30), (.29, 10, 30), (.29, 20, 60), (.5, 20, 30))  # amplitude, endurance, period


def planet(job):
    seed, amplitude, tau, period, rule = job
    g = np.random.Generator(np.random.PCG64DXSM([seed, 5150]))
    n, flux = 8000, 917 / 5.67e-8
    gray = 1 - 295.5**4 / (flux * 1.26)
    shade, health, living = np.full(n, gray), np.ones(n), np.ones(n, bool)
    noise, total, alive = g.normal(0, .03), 0., 1
    for t in range(3600):
        light = 1.26 * (1 + amplitude * min(1, t / 840) * np.sin(2 * np.pi * t / period)) * (1 + noise)
        noise = 14 / 15 * noise + .03 * np.sqrt(1 - (14 / 15)**2) * g.normal()
        if t >= 840:
            total += health[living].sum() / n
        if not living.any():
            alive = 0
            break
        albedo = np.where(living, shade, gray).mean()
        T = (flux * light * (1 - albedo))**.25
        w = np.clip(1 - .003265 * (T + 20 * (albedo - shade) - 295.5)**2, 0, None)
        chance = w
        if rule == "gray births":
            local = (flux * light * (1 - gray))**.25 + 20 * (gray - shade)
            chance = np.clip(1 - .003265 * (local - 295.5)**2, 0, None)
        seeds = np.zeros(n, int)
        seeds[living] = g.poisson(chance[living] * health[living])
        mothers, old = np.repeat(np.arange(n), seeds), shade.copy()
        for _ in range(20):
            health = np.minimum(1, health + (w * (1 - health) - (1 - w)) / tau / 20)
            living &= health > 1e-12
        living &= g.random(n) >= .1
        empty = np.flatnonzero(~living)
        g.shuffle(empty)
        g.shuffle(mothers)
        m = min(len(empty), len(mothers))
        site = empty[:m]
        inherited = old[site] if rule == "no competition" else old[mothers[:m]]
        shade[site] = np.clip(inherited + (0 if rule == "one shade" else g.normal(0, .008, m)), 0, 1)
        health[site], living[site] = 1, True
    return dict(amplitude=amplitude, tau=tau, period=period, rule=rule, seed=seed, P=total / 2760, alive=alive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    work = [(s, a, t, p, r) for s in range(8) for a, t, p in SETTINGS for r in RULES]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(pool.map(planet, work))
    table.to_csv(args.out / "independent.csv", index=False, float_format="%.6g")
    print(table.groupby(["amplitude", "tau", "period", "rule"], sort=False).P.median().unstack().round(2).to_string())
