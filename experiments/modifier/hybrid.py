"""Compare single and mixed sinusoidal irradiance in the mutation-size pilot.

The run is the unit of replication. A row is one paired history.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from math import lcm
from pathlib import Path
import numpy as np

from study import N, D, PILOT, p, sw, peaks, TERMS
from followup import SIZES
import robust

FAST, SLOW = 30, 200
JOINT = lcm(FAST, SLOW)
TAIL = 3 * JOINT
COMPONENT = p.L0 / 4
PHASES = (0, 30, 60, 90)
RULES = ("reflect", "clip")
WAVES = {f"both_{deg}": (COMPONENT, COMPONENT, deg) for deg in PHASES}
for label, factor in (("component", 1.), ("rms", np.sqrt(2.)), ("peak", 2.)):
    WAVES["fast_" + label] = (COMPONENT * factor, 0., 0)
    WAVES["slow_" + label] = (0., COMPONENT * factor, 0)
WIDTH = np.log(p.HIGH) - np.log(p.LOW)
FIELDS = ("wave rule seed fixed skipped first_miss light_rms dim bright error error600 "
          "split_dates share_min share_max geometric full trough both min_period separated "
          "small_share large_share " + " ".join(TERMS)).split()


def light(wave):
    f, s, deg = WAVES[wave]
    t = np.arange(p.STEPS)
    z = (f * np.sin(2 * np.pi * t / FAST + np.deg2rad(deg)) +
         s * np.sin(2 * np.pi * t / SLOW))
    y = p.L0 + np.minimum(1., t / p.RISE) * z
    final = y[-TAIL:] / p.L0 - 1
    assert abs(final.mean()) < 1e-13
    rms = np.sqrt(np.mean(final ** 2))
    assert abs(rms - np.hypot(f, s) / np.sqrt(2.) / p.L0) < 1e-13
    return y, dict(light_rms=rms, dim=final.min(), bright=final.max())


def run(job, return_state=False):
    wave, rule, seed, fixed = job
    L, stats = light(wave)
    # Use the pilot's mixture stream for every condition. Only at a pause
    # can the number of draws used by two otherwise matched branches differ.
    rng = np.random.default_rng([2026, 1218, 8, 315, SLOW, seed])
    a, m = np.full(N, sw.OPT), np.full(N, p.START)
    x = np.log(m)
    balance = np.zeros(len(TERMS))
    skipped = first = 0
    values = np.empty((TAIL, 5))
    temp = np.empty(TAIL)
    marks, shares = [], []
    for j in range(p.STEPS):
        k = j - (p.STEPS - TAIL)
        A = a.mean()
        T = (sw.S * L[j] * (1 - A) / sw.SIG) ** .25
        if k >= 0:
            temp[k] = T
            if fixed is None:
                # The pilot samples the adults immediately before replacement.
                unit = np.clip((x - np.log(p.LOW)) / WIDTH, 0., 1.)
                depth, passes = peaks(unit, WIDTH, 30)
                lo, hi = (m < p.START).mean(), (m > .08).mean()
                values[k] = (depth > .35, passes, min(lo, hi) >= .1, lo, hi)
                if k >= TAIL - JOINT and k % (SLOW // 8) == 0:
                    score = robust.score(m, p.LOW, p.HIGH)
                    assert abs(depth - score) < 1e-12
                    marks.append(score > .35)
                    shares.append((m > robust.CUT).mean())
        w = np.maximum(0., 1 - sw.K * (T + sw.Q * (A - a) - p.TOPT) ** 2)
        total = w.sum()
        if total < 1e-9:
            skipped += 1
            first = first or j + 1
            continue
        deaths = rng.choice(N, D, replace=False)
        parents = rng.choice(N, D, p=w / total)
        size = m[parents] if fixed is None else fixed
        children = robust.bound(a[parents] + rng.normal(0, 1, D) * size, rule)
        noise = p.COPY * rng.normal(0, 1, D)  # consume the same draws in the fixed arms
        if fixed is None:
            copies = np.clip(m[parents] * np.exp(noise), p.LOW, p.HIGH)
            xc = np.log(copies)
            avg, expected = x.mean(), (w * x).sum() / total
            actual, eps = x[parents].mean(), noise.mean()
            balance += (D / N) * np.array([expected - avg, actual - expected,
                                          avg - x[deaths].mean(), eps,
                                          xc.mean() - actual - eps])
            m[deaths], x[deaths] = copies, xc
        a[deaths] = children
    err = (temp - p.TOPT) ** 2
    result = dict(wave=wave, rule=rule, seed=seed, fixed=fixed, skipped=skipped,
                  first_miss=first, error=np.sqrt(np.mean(err)),
                  error600=np.sqrt(np.mean(err[-JOINT:])), **stats)
    if fixed is None:
        assert len(marks) == 24
        assert abs(x.mean() - np.log(p.START) - balance.sum()) < 1e-10
        result.update(split_dates=sum(marks), share_min=min(shares), share_max=max(shares),
                      geometric=np.exp(x.mean()), full=int(all(marks)),
                      min_period=values[:, 1].reshape(3, JOINT).mean(axis=1).min(),
                      **dict(zip(TERMS, balance)))
        result.update(zip(("trough", "both", "separated", "small_share", "large_share"),
                          values.mean(axis=0)))
    return (result, a, m) if return_state else result


def jobs():
    for wave in WAVES:
        for rule in RULES:
            for seed in p.SEEDS:
                yield wave, rule, seed, None
    for size in SIZES:
        for rule in RULES:
            for seed in p.SEEDS:
                yield "both_0", rule, seed, size


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def generate(path, workers):
    if path.exists():
        raise FileExistsError(path)
    with path.open("x", newline="") as f, ProcessPoolExecutor(workers) as pool:
        out = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        out.writeheader()
        for i, row in enumerate(pool.map(run, jobs()), 1):
            out.writerow(row)
            if i % len(p.SEEDS) == 0:
                f.flush()
                print(i, row["wave"], row["rule"], row["fixed"], flush=True)


def check(rows):
    assert [(r["wave"], r["rule"], int(r["seed"]), float(r["fixed"]) if r["fixed"] else None)
            for r in rows] == list(jobs())
    arch = {(r["version"], int(r["seed"])): r for r in read(PILOT / "robust.csv")
            if r["light"] == "3 + 20 lifetimes"}
    comparisons = 0
    for r in rows:
        assert (int(r["first_miss"]) == 0) == (int(r["skipped"]) == 0)
        if r["fixed"]:
            continue
        assert abs(sum(float(r[k]) for k in TERMS) - np.log(float(r["geometric"])/p.START)) < 1e-10
        assert 0 <= float(r["min_period"]) <= float(r["both"]) <= float(r["trough"]) <= 1
        if r["wave"] != "both_0":
            continue
        ref = arch["reflect" if r["rule"] == "reflect" else "linked", int(r["seed"])]
        for col in ("error", "skipped", "geometric", "share_min", "share_max", "split_dates"):
            value = r["error600"] if col == "error" else r[col]
            assert abs(float(value) - float(ref[col])) < 1e-11, (r["rule"], r["seed"], col)
        comparisons += 1
    assert comparisons == 2 * len(p.SEEDS)
    print("Original mixed histories matched:", comparisons)


def report(rows):
    """Report uninterrupted runs. Count both directions of paired comparisons."""
    active = {(r["rule"], int(r["seed"])): float(r["error"]) for r in rows
              if not r["fixed"] and r["wave"] == "both_0" and not int(r["skipped"])}
    print("history rule complete all24 sustained median_time median_separated median_error_K")
    for wave in WAVES:
        for rule in RULES:
            part = [r for r in rows if r["wave"] == wave and r["rule"] == rule and not r["fixed"]]
            ok = [r for r in part if not int(r["skipped"])]
            print(wave, rule, len(ok), sum(int(r["full"]) for r in ok),
                  sum(float(r["both"]) >= .9 for r in ok),
                  *(round(np.median([float(r[k]) for r in ok]), 4) if ok else "-"
                    for k in ("both", "separated", "error")))
    print("fixed_size rule matched lower_error_than_inherited median_error_K median_paired_change_K")
    for size in SIZES:
        for rule in RULES:
            pairs = [(float(r["error"]), active[rule, int(r["seed"])]) for r in rows
                     if r["fixed"] and float(r["fixed"]) == size and r["rule"] == rule
                     and not int(r["skipped"]) and (rule, int(r["seed"])) in active]
            print(size, rule, len(pairs), sum(a < b for a, b in pairs),
                  round(np.median([a for a, b in pairs]), 4) if pairs else "-",
                  round(np.median([a - b for a, b in pairs]), 4) if pairs else "-")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    cmd = cli.parse_args()
    if cmd.run:
        generate(cmd.file, cmd.workers)
    rows = read(cmd.file)
    check(rows)
    report(rows)
