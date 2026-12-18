"""Reproduce the two-region comparisons from gray founders.

The nominal lifetime is ten scheduled updates. Historical populations remain
untouched by each probe. All output goes to a new directory.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

import planet as p
from planet import sw

FIRST = range(307, 407)
REPEAT = range(407, 507)
NEW = range(830701, 830801)


def western(x, seed, sign, rule, predict):
    y = p.paint(x, seed, sign)
    initial = p.temperature(p.state(y))
    if predict:
        a, b = p.forecast(y, rule)
        estimate = dict(seed=seed, sign=sign, rule=rule, current=initial, pred1=a, pred2=b)
    else:
        estimate = None
    h = p.streams(seed, 981)
    row = dict(seed=seed, sign=sign, rule=rule, temp0=initial, east0=y[1].mean())
    missed = 0
    for i in range(1, 11):
        missed += p.update(y, h, sw.L0, rule=rule, first=i == 1)
        if i in (1, 2, 10):
            row[f"temp{i}"] = p.temperature(p.state(y))
            row[f"east{i}"] = y[1].mean()
            row[f"wait{i}"] = missed
    return row, estimate


def light_trial(x, seed, climate):
    """Test both signs of a sustained 12% change in irradiance on fresh copies."""
    errors = []
    missed = 0
    for sign in (-1, 1):
        level = sw.L0 * (1 + sign * .12)
        y = [a.copy() for a in x]
        h = p.streams(seed, 805)
        trace = [p.temperature(p.state(y), level) - sw.TOPT]
        for _ in range(10):
            missed += p.update(y, h, level, climate=climate)
            trace.append(p.temperature(p.state(y), level) - sw.TOPT)
        errors.append(trace)
    rms = np.mean(np.square(errors), axis=0) ** .5
    return dict(light_wait=missed, initial=rms[0], one=rms[1], two=rms[2],
                rapid=int(2 * rms[2] <= rms[0]))


def peaks(a):
    depth, _ = sw.distribution(a)
    if depth <= .35:
        return 0, 0
    h = np.histogram(a, bins=30, range=(0., 1.))[0]
    v = np.convolve(np.pad(h, 1, mode="edge"), [.25, .5, .25], "valid")
    tops = np.nonzero((v > np.r_[-np.inf, v[:-1]]) & (v >= np.r_[v[1:], -np.inf])
                      & (v > .05 * v.max()))[0]
    i, j = sorted(tops, key=lambda a: v[a])[-2:]
    return 1, abs(int(j) - int(i)) / 30


def distributions(x, seed, date, moved, climate):
    a = np.concatenate(x)
    w, e = x
    values = dict(seed=seed, date=date, moved=moved, climate=climate,
                  between=(15 / 64) * (w.mean() - e.mean()) ** 2 / a.var())
    histograms = []
    for key, shades in (("planet", a), ("west", w), ("east", e)):
        values[key + "_split"], values[key + "_gap"] = peaks(shades)
        values[key + "_dark"] = (shades < sw.OPT).mean()
        if seed == 323 and climate == "shared":
            counts = np.histogram(shades, 50, (0, 1))[0]
            histograms.extend(dict(seed=seed, date=date, moved=moved, region=key,
                                   bin=i, count=int(n)) for i, n in enumerate(counts))
    return values, histograms


def preferences(x, seed, shift):
    """Use one identical base temperature with opposing growth optima."""
    y = [a.copy() for a in x]
    miss = p.update(y, p.streams(seed, 1805), sw.L0,
                    fixed=(sw.TOPT, x[0].mean(), x[1].mean()),
                    targets=(sw.TOPT + shift, sw.TOPT - shift))
    return dict(seed=seed, west_shift=shift, wait=miss,
                west=y[0].mean() - x[0].mean(), east=y[1].mean() - x[1].mean())


def simulate(job):
    seed, climate = job
    x, pauses, readings = p.expose(seed, climate)
    group = "first" if seed in FIRST else "repeat" if seed in REPEAT else "forecast"
    meta = dict(seed=seed, climate=climate, batch=group, exposure_wait=pauses)
    out = {k: [] for k in ("episodes", "responses", "placement", "profiles",
                           "objectives", "forecasts")}
    local = "global" if climate == "global" else "shared"
    extended = climate in ("shared", "global") and group != "repeat"
    for date in (["cycles", "steady"] if extended else ["cycles"]):
        if date == "steady":
            h = p.streams(seed, 2)
            wait = sum(p.update(x, h, sw.L0, mutate=True, climate=climate)
                       for _ in range(360))
        else:
            wait = 0
        y, prep = p.prepare(x, seed, climate, readings)
        if climate == "shared" and group == "first" and date == "cycles":
            out["objectives"] = [preferences(y, seed, d) for d in (-5, 5)]
        if group != "forecast":
            for moved in ([0, 1] if extended and date == "steady" else [0]):
                sites = y
                if moved:
                    a = np.concatenate(y)
                    z = np.random.default_rng([288, 7641, seed]).permutation(a)
                    np.testing.assert_array_equal(np.sort(a), np.sort(z))
                    sites = [z[:5000], z[5000:]]
                info, bins = distributions(sites, seed, date, moved, climate)
                info.update(light_trial(sites, seed, local))
                out["placement"].append(info)
                out["profiles"].extend(bins)
        if climate == "global":
            continue  # The global reference is used only for the light test.
        trial = dict(**meta, date=date, steady_wait=wait, prep_wait=prep)
        if date == "cycles" and climate in ("shared", "separate") and group != "forecast":
            raw = [western(x, seed, z, "both", False)[0] for z in (-1, 1)]
            trial["immediate"] = int(all(abs(r["temp1"] - sw.TOPT) <= p.BAND for r in raw))
        out["episodes"].append(trial)
        rules = ("both",)
        if climate == "shared" and group != "repeat":
            rules = ("both", "west")
            if group == "first" and date == "cycles":
                rules += ("masked", "east")
        for rule in rules:
            for z in (-1, 1):
                row, pred = western(y, seed, z, rule, len(rules) > 1 and rule in ("both", "west"))
                row.update(date=date, climate=climate)
                out["responses"].append(row)
                if pred:
                    pred.update(date=date)
                    out["forecasts"].append(pred)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pilot", action="store_true", help="Run four archived histories only")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    jobs = [(s, c) for s in (*FIRST, *REPEAT) for c in ("shared", "separate", "donor")]
    jobs += [(s, "global") for s in FIRST]
    jobs += [(s, "shared") for s in NEW]
    if args.pilot:
        jobs = [(s, c) for s, c in jobs if s in (307, 323, 351, 407)]
    rows = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(simulate, jobs), 1):
            for name, items in result.items():
                rows.setdefault(name, []).extend(items)
            if i % 100 == 0:
                print(i, "of", len(jobs), flush=True)
    for name, values in rows.items():
        pd.DataFrame(values).to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    main()
