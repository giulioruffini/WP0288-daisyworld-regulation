"""Run the planets of Section 3.6 and Supplement S8 from seed.

python3 simulate.py planets --out DIR [--workers 4] [--seeds 0 1 2]

Every planet starts with 8,000 healthy gray daisies and is kept, including those
that die out. A planet without daisies adds zero to the score.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from planet import MEAN_LIGHT, OPTIMUM, PERIOD, RAMP, READOUT, RULES, STATE, demographic, main_model, sunlight

T, SURFACE, COVER, HEALTH, DARK = (STATE.index(k) for k in ("T_felt", "T_surface", "cover", "health", "dark"))


def rms(temperature):
    return np.mean((temperature - OPTIMUM)**2)**.5 if len(temperature) else np.nan


def score(record):
    """Healthy life at full amplitude and over the whole run, with the fate of the planet."""
    end = record[RAMP:]
    living = end[:, COVER] > 0
    empty = record[:, COVER] == 0
    return dict(P=end[:, HEALTH].mean(), P_all=record[:, HEALTH].mean(), cover=end[:, COVER].mean(),
                alive=int(not empty[-1]), extinct_at=np.argmax(empty) if empty.any() else np.nan,
                rms_felt=rms(end[living, T]), rms_surface=rms(end[living, SURFACE]))


def planets(job):
    tau, amplitude, rule, seed = job
    record = demographic(seed, sunlight(seed, amplitude), rule, tau)
    return dict(tau=tau, amplitude=amplitude, rule=rule, seed=seed, **score(record))


def periods(job):
    tau, period, rule, seed = job
    record = demographic(seed, sunlight(seed, .29, period), rule, tau)
    return dict(tau=tau, period=period, rule=rule, seed=seed, **score(record))


def readouts(job):
    amplitude, rule, seed = job
    record, passive = main_model(seed, sunlight(seed, amplitude), rule)
    row = dict(zip(READOUT, record[RAMP:].mean(0)))
    row = dict(amplitude=amplitude, rule=rule, seed=seed, rms_felt=rms(record[RAMP:, 0]),
               rms_surface=rms(record[RAMP:, 1]), **{k: row[k] for k in READOUT[2:]})
    for i, tau in enumerate((10, 20, 30)):
        row[f"health{tau}"] = passive[RAMP:, i, 0].mean()
        row[f"deaths{tau}"] = passive[RAMP:, i, 1].sum()
    return row


def cycles(job):
    """Mean health per site in each light cycle, for Figure S21A,B."""
    tau, rule, seed = job
    health = demographic(seed, sunlight(seed, .29), rule, tau)[:, HEALTH].reshape(-1, PERIOD).mean(1)
    return [dict(tau=tau, rule=rule, seed=seed, cycle=i + 1, health=h) for i, h in enumerate(health)]


def phases(job):
    """Median course of the first ten cycles at full amplitude, while daisies live."""
    tau, rule, seed = job
    record = demographic(seed, sunlight(seed, .29)[:RAMP + 10 * PERIOD], rule, tau)
    record = record[RAMP:].reshape(10, PERIOD, -1)
    record = record[record[:, :, COVER].min(1) > 0]
    course = np.median(record, 0)
    return [dict(tau=tau, rule=rule, seed=seed, cycles=len(record), phase=j, T=x[T], cover=x[COVER], dark=x[DARK])
            for j, x in enumerate(course)]


def births(job):
    """Health at birth and the supply of seeds, at an endurance of two lifetimes."""
    newborn, seeds, amplitude, rule, seed = job
    record = demographic(seed, sunlight(seed, amplitude), rule, 20, seeds=seeds, newborn=newborn)
    return dict(newborn=newborn, seeds=seeds, amplitude=amplitude, rule=rule, seed=seed,
                P=record[RAMP:, HEALTH].mean(), alive=int(record[-1, COVER] > 0))


def jobs(study, seeds):
    grid = lambda *axes: [(*x, s) for s in seeds for x in product(*axes)]
    if study == "planets":
        return grid((10, 20, 30), (.29, .4, .5), RULES) + grid((20,), (0.,), ("both",))
    if study == "readouts":
        return grid((0.,), ("both",)) + grid((.29, .4, .5), RULES)
    if study == "periods":
        return grid((5, 10, 15, 20, 30, 40), (10, 15, 20, 30, 40, 60, 90, 120), ("both", "gray climate", "one shade"))
    if study == "cycles":
        return grid((20, 10), ("both", "gray births", "no competition", "one shade"))
    if study == "phases":
        return grid((10, 20), ("both",))
    return grid(("parent", 1.), (1.,), (.15, .2, .25, .29), ("both", "one shade")) \
        + grid((1.,), (.5, 2.), (.29, .4), ("both", "one shade"))


STUDIES = dict(planets=(planets, 30), readouts=(readouts, 30), periods=(periods, 8),
               cycles=(cycles, 30), phases=(phases, 12), births=(births, 8))


def simulate(study, workers, seeds=None):
    function, n = STUDIES[study]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(function, jobs(study, range(n) if seeds is None else seeds), chunksize=2))
    if isinstance(rows[0], list):
        rows = [x for group in rows for x in group]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = simulate(args.study, args.workers, args.seeds)
    table.to_csv(args.out / f"{args.study}.csv", index=False, float_format="%.6g")
    print(f"{len(table)} rows in {args.out / args.study}.csv")
