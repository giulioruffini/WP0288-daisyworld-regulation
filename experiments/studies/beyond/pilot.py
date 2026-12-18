"""Test additional rules for growth, mutation, dormancy and grazing."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "controls"))
sys.path.insert(0, str(ROOT / "src" / "daisyworld"))
from replay import starting, sw  # noqa: E402

N, D, L0, TOPT = sw.N, sw.D, sw.L0, sw.TOPT
MEMORY = 3.0
SETTINGS = {                       # lead, shift, size, directed, bank, graze
    "paper":    (0., 0., 0., 0., 0., 0.),
    "trend":    (.5, 0., 0., 0., 0., 0.),
    "plastic":  (0., .001, 0., 0., 0., 0.),
    "size":     (0., 0., .5, 0., 0., 0.),
    "directed": (0., 0., 0., .005, 0., 0.),
    "both":     (0., 0., .5, .002, 0., 0.),
    "bank":     (0., 0., 0., 0., .05, 0.),
    "grazers":  (0., 0., 0., 0., 0., 2.),
}
BANK_LIFE = 10_000
SEEDS = range(7, 107)
LAST = 540


class Planet:
    def __init__(self, name, a, rng):
        self.lead, self.shift, self.size, self.directed, self.germinate, self.graze = SETTINGS[name]
        self.a, self.rng = a, rng
        self.remembered = np.full(N, TOPT)
        self.last = np.full(N, TOPT)
        self.bank = np.full(N, sw.OPT)

    def follow(self, levels):
        a, rng = self.a, self.rng
        temps, done = np.empty(len(levels)), np.empty(len(levels), bool)
        for j, level in enumerate(levels):
            shade = np.clip(a + self.shift * (self.last - TOPT), 0, 1) if self.shift else a
            A = shade.mean()
            T = (sw.S * level * (1 - A) / sw.SIG) ** .25
            own = T + sw.Q * (A - shade)
            trend = own - self.remembered
            felt = own + self.lead * trend if self.lead else own
            w = np.maximum(0., 1 - sw.K * (felt - TOPT) ** 2)
            self.remembered = self.remembered + trend / MEMORY
            self.last = own
            temps[j] = T
            total = w.sum()
            done[j] = total >= 1e-9
            if not done[j]:
                continue
            if self.graze:
                hist = np.histogram(a, bins=50, range=(0., 1.))[0]
                risk = 1 + self.graze * hist[np.minimum((a * 50).astype(int), 49)] / hist.max()
                deaths = rng.choice(N, D, replace=False, p=risk / risk.sum())
            else:
                deaths = rng.choice(N, D, replace=False)
            parents = rng.choice(N, D, p=w / total)
            noise = rng.normal(0, sw.MUT, D)
            if self.size:
                noise *= 1 + self.size * abs(trend[parents])
            young = np.clip(a[parents] + self.directed * trend[parents] + noise, 0, 1)
            if self.germinate:
                seeds = young.copy()
                sprout = rng.random(D) < self.germinate
                young[sprout] = self.bank[rng.integers(0, N, int(sprout.sum()))]
                stored = rng.random(D) < N / (D * BANK_LIFE)
                self.bank[rng.integers(0, N, int(stored.sum()))] = seeds[stored]
            a[deaths] = young
            self.remembered[deaths] = self.remembered[parents]
            self.last[deaths] = self.last[parents]
        return temps, done


def rms(x):
    return float(np.sqrt(np.mean((np.asarray(x) - TOPT) ** 2)))


def history(job):
    name, seed = job
    a, levels, rng = starting(seed, "gradual")
    planet = Planet(name, a, rng)
    T, done = planet.follow(levels)
    row = dict(variant=name, seed=seed, gradual_complete=int(done.all()), gradual_error=rms(T[-LAST:]),
               gradual_spread=float(a.std()), split=int(sw.distribution(a)[0] > .35))
    T, done = planet.follow(np.full(sw.LENGTH, L0))
    row.update(calm_error=rms(T[-600:]), calm_spread=float(a.std()))
    T, done = planet.follow(levels[-LAST:])
    row.update(return_complete=int(done.all()), return_skipped=int((~done).sum()), return_error=rms(T))
    a2, levels2, rng2 = starting(seed, "full")
    T, done = Planet(name, a2, rng2).follow(levels2)
    row.update(atonce_complete=int(done.all()), atonce_skipped=int((~done).sum()), atonce_error=rms(T[-LAST:]))
    return row


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    jobs = [(name, seed) for name in SETTINGS for seed in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(history, jobs, chunksize=4))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(SEEDS)
    print(f"{n} histories per variant; errors are medians in kelvin; 'complete' means no skipped update")
    print(f"{'variant':>9s} | gradual: complete  error | calm error | return: complete  skipped | at once: complete  skipped | two groups")
    for name in SETTINGS:
        x = [r for r in rows if r["variant"] == name]
        med = lambda k: float(np.median([r[k] for r in x]))
        tot = lambda k: sum(r[k] for r in x)
        print(f"{name:>9s} | {tot('gradual_complete'):>17d} {med('gradual_error'):>6.1f} | {med('calm_error'):>10.2f} | "
              f"{tot('return_complete'):>16d} {med('return_skipped'):>8.0f} | {tot('atonce_complete'):>17d} {med('atonce_skipped'):>8.0f} | {tot('split'):>5d}")


if __name__ == "__main__":
    main()
