"""Reproduce the two limited-birth comparisons in WP0288 Supplement S1.4.

The founding experiment uses 40 new pairs. The testing-only comparison
recovers the 100 archived pairs and changes the birth rule only at test.
All trials keep mutation active. Normal execution checks the deposited CSVs.
Use --write and a new output directory to create independent copies.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import cohorts as archive
from tables import check_csv_bytes
import feedback_history as history

N, D = 8000, 800
GRAY, T0 = archive.GRAY, 295.5
TICKS = np.arange(46 * 30)
EXPOSURE = 1.26 + .36 * np.minimum(1., TICKS / 840) * np.sin(2 * np.pi * TICKS / 30)
LEVELS = 1.26 + .36 * np.sin(2 * np.pi * np.arange(30) / 30)


def temperature(albedo, light):
    return (917. * light * (1. - albedo) / 5.67e-8)**.25


def advance(shades, present, light, communication, rng):
    """Select deaths among sites, then fill as many vacancies as possible."""
    A = shades.mean()
    T = temperature(A, light)
    ref = A if communication else GRAY
    offset = temperature(ref, light) + 20. * (ref - shades) - T0
    weights = (1. - .003265 * offset**2).clip(min=0.)
    weights[~present] = 0.
    total = weights.sum()

    # Potential parents include adults about to die. A sampled empty site
    # causes no death. All vacancies, including earlier ones, can be filled.
    occupied = int(present.sum())
    selected = rng.choice(N, D, replace=False)
    deaths = int(present[selected].sum())
    present[selected] = False
    empty = np.flatnonzero(~present)
    assert len(empty) == N - occupied + deaths

    # Superpose independent Poisson supplies. Conditional on the total,
    # parents of the retained offspring are iid with probabilities w_i / sum w_i.
    supply = int(rng.poisson(total)) if total else 0
    births = min(supply, len(empty))
    if births:
        sites = rng.choice(empty, births, replace=False)
        parents = rng.choice(N, births, replace=True, p=weights / total)
        assert np.all(weights[parents] > 0.)
        new = shades[parents] + rng.normal(0., .008, births)
        shades[sites] = new.clip(0., 1.)
        present[sites] = True
    shades[~present] = GRAY
    count = int(present.sum())
    assert count == occupied - deaths + births
    assert (count < N) == (supply < len(empty))
    return T, count, deaths, births, int(total == 0.)


def rms(values):
    return np.sqrt(np.mean((np.asarray(values) - T0)**2))


def trial(start, seed, phase, mode, condition, key):
    x = start.copy()
    present = np.ones(N, dtype=bool)
    rng = np.random.default_rng([288, seed, phase, key])
    row = dict(condition=condition, seed=seed, phase=phase, evolution=mode)
    for cycle in (1, 2):
        values = [advance(x, present, LEVELS[(phase + j) % 30], True, rng)
                  for j in range(30)]
        temp, count, deaths, births, no_parents = map(np.array, zip(*values))
        row.update({f"minimum{cycle}":count.min(), f"final{cycle}":count[-1],
                    f"declines{cycle}":sum(births < deaths),
                    f"zero_parents{cycle}":sum(no_parents),
                    f"rms{cycle}":rms(temp)})
    return row


def from_founding(seed):
    trials, histories = [], []
    for mode in ("closed","separate"):
        x = np.full(N, GRAY)
        present = np.ones(N, dtype=bool)
        rng = np.random.default_rng([288, seed, 71008])
        values = []
        for j, L in enumerate(EXPOSURE):
            values.append(advance(x, present, L, mode == "closed", rng))
            if j >= 1350:
                phase = j - 1349
                if (phase-1)%5 == seed%5:
                    assert present.all()
                    trials.append(trial(x, seed, phase, mode, "founding", 71009))
        temp, count, deaths, births, no_parents = map(np.array, zip(*values))
        underfull = np.flatnonzero(count < N) + 1
        histories.append(dict(seed=seed, evolution=mode, minimum=count.min(),
                              declines=sum(births < deaths), zero_parents=sum(no_parents),
                              below_full=len(underfull), last_below_full=underfull.max(initial=0),
                              final=count[-1], rms=rms(temp[-540:]), sd=x[present].std()))
    return histories, trials


def at_test(record):
    seed, mode = record["seed"], record["signal"]
    states = []
    history.recover(record, final_cycle=states)
    return [trial(x, seed, phase, mode, "test_only", 71007)
            for phase, x in enumerate(states,1) if phase%5 == seed%5]


def store(args, rows, name):
    frame = pd.DataFrame(rows)
    raw = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    file = args.out / (name + ".csv")
    if args.write:
        with file.open("xb") as stream:
            stream.write(raw)
    check_csv_bytes(file, raw)
    print(name, len(rows), sha256(raw).hexdigest())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    archive.args = args
    histories, trials = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for h, t in pool.map(from_founding, range(1,41)):
            histories.extend(h)
            trials.extend(t)
    assert len(histories)==80 and len(trials)==480
    store(args, histories, "cover_histories")
    source = archive.experiment("temperature/data/histories.csv")
    source = source[source.series.eq("sine") & source.signal.isin(["closed","separate"])]
    assert len(source)==200 and source.strict.eq(1).all()
    with TemporaryDirectory() as work:
        (Path(work)/"switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
        with ProcessPoolExecutor(args.workers,initializer=history.setup,initargs=(work,)) as pool:
            for t in pool.map(at_test, source.sort_values(["seed","signal"]).to_dict("records")):
                trials.extend(t)
    assert len(trials)==1680
    store(args, trials, "cover_trials")


if __name__=="__main__":
    main()
