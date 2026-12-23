"""Recover the Figure S1 populations and test both histories under shared feedback.

The SHA-256 digests of the light, all final shades and subsequent random draws
must agree with the archived values before testing. Only the test is new.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import cohorts as archive
from exposure_inputs import Mutations, sine
from tables import check_csv_bytes


def digest(a):
    return sha256(a.astype("<f8").tobytes()).hexdigest()


def setup(folder):
    global sw
    sys.path.insert(0, str(folder))
    import switch as sw
    assert Path(sw.__file__).parent == Path(folder)
    assert (sw.N, sw.D, sw.MUT, sw.Q, sw.PERIOD) == (8000, 800, .008, 20, 30)


def temperature(A, L):
    return (sw.S * L * (1 - A) / sw.SIG) ** .25


def recover(row, final_cycle=None, observe=None):
    """Match the two fixed offsets in experiments/temperature/compare.py."""
    rng = np.random.default_rng(row["seed"])
    rng.normal(sw.OPT, .02, sw.N)
    rng.normal(size=1380)
    rng = Mutations(rng, row["seed"])
    a = np.full(sw.N, sw.OPT)
    t = np.arange(1380)
    levels = sw.L0 + .36 * np.minimum(1., t / 840) * sine()
    assert digest(levels) == row["light_sha256"]
    live = row["signal"] == "thermal"
    assert live or row["signal"] in ("separate", "closed")
    closed = row["signal"] == "closed"
    actual = np.empty(len(levels))
    eligible = []
    for j, L in enumerate(levels):
        if observe is not None:
            observe(j, a)
        if j >= 1350:
            # At the start of each of the 30 updates, ask if the population
            # has an eligible parent at mean light under ordinary feedback.
            T0 = temperature(a.mean(), sw.L0)
            local = T0 + sw.Q * (a.mean() - a)
            total = np.maximum(0., 1 - sw.K * (local - sw.TOPT)**2).sum()
            eligible.append(int(total >= 1e-9))
        actual[j] = temperature(a.mean(), L)
        T = actual[j] if live or closed else temperature(sw.OPT, L)
        reference = a.mean() if closed else sw.OPT
        w = np.maximum(0., 1 - sw.K * (T + sw.Q * (reference - a) - sw.TOPT)**2)
        assert w.sum() >= 1e-9
        lost = rng.choice(sw.N, sw.D, replace=False)
        parents = rng.choice(sw.N, sw.D, p=w / w.sum())
        a[lost] = np.clip(a[parents] + rng.normal(0., sw.MUT, sw.D), 0., 1.)
        if final_cycle is not None and j >= 1350:
            final_cycle.append(a.copy())
    assert digest(a) == row["sha256"]
    assert digest(rng.random(8)) == row["draws_sha256"]
    assert abs(np.mean((actual[-540:] - sw.TOPT)**2)**.5 - row["rms"]) < 1e-10
    return a, eligible


def challenge(a, seed, kind):
    """Use the common test or one of the two ways of matching temperature in S7.2."""
    x = a.copy()
    L = sw.L0
    prep = 0
    if kind == "common":
        rng = np.random.default_rng([288, seed, 52088])
        for _ in range(10):
            if sw.update(x, L, rng, False) is None:
                break
            prep += 1
    elif kind == "mean":
        A = a.mean()
        scale = min(sw.OPT / A, (1. - sw.OPT) / (1. - A))
        x = sw.OPT + scale * (a - A)
    else:
        assert kind == "light"
        L *= (1. - sw.OPT) / (1. - a.mean())
    t0 = temperature(x.mean(), L)
    assert kind == "common" or abs(t0 - sw.TOPT) < 1e-10
    ready = kind != "common" or prep == 10
    result = dict(test=kind, prep=prep, ready=int(ready), base_L=L,
                  base_T=t0, mean=x.mean(), sd=x.std(), initial_hash=digest(x))
    traces = np.full((2, 10), np.nan)
    for i, (name, factor) in enumerate((("dim", .88), ("bright", 1.12))):
        y = x.copy()
        rng = np.random.default_rng([288, seed, 52089])
        if ready:
            traces[i, 0] = temperature(y.mean(), L * factor)
            for j in range(1, 10):
                if sw.update(y, L * factor, rng, False) is None:
                    break
                traces[i, j] = temperature(y.mean(), L * factor)
        result.update({name + str(j): value for j, value in enumerate(traces[i])})
    errors = np.sqrt(np.mean((traces - sw.TOPT)**2, axis=0))
    result.update({f"E{j}": value for j, value in enumerate(errors)})
    return result


def pair(rows):
    results = []
    phases = []
    for row in rows:
        a, eligible = recover(row)
        phases.append(dict(seed=row["seed"], signal=row["signal"],
                           **{f"phase{j}": v for j, v in enumerate(eligible)}))
        for test in ("common", "mean", "light"):
            item = dict(seed=row["seed"], signal=row["signal"], evolved_hash=digest(a),
                        evolved_mean=a.mean(), evolved_sd=a.std())
            results.append(dict(**item, **challenge(a, row["seed"], test)))
    return results, phases


def write_or_check(args, table, filename):
    output = args.out / filename
    contents = table.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if args.write:
        with output.open("x") as stream:
            stream.write(contents)
    else:
        check_csv_bytes(output, contents.encode())
    print(filename, len(table), "rows.", sha256(contents.encode()).hexdigest()[:16])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    archive.args = args
    data = archive.experiment("temperature/data/histories.csv")
    data = data.query('series=="sine" and signal in ["thermal","separate"]')
    assert set(data.seed) == set(range(12001, 12101)) and data.strict.eq(1).all()
    assert data.groupby("seed").signal.nunique().eq(2).all() and len(data) == 200
    jobs = [d.to_dict("records") for _, d in data.groupby("seed")]
    with TemporaryDirectory() as work:
        (Path(work) / "switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
        with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(work,)) as pool:
            records, phases = zip(*pool.map(pair, jobs))
    table = pd.DataFrame([r for result in records for r in result])
    counts = pd.DataFrame([r for result in phases for r in result])
    write_or_check(args, counts, "feedback_phases.csv")
    write_or_check(args, table, "feedback_history.csv")
    for key, d in table.groupby(["test", "signal"]):
        scores = d[["E0", "E1", "E2", "E9"]]
        print(key, "n", len(d), "measured", scores.count().tolist(),
              "median", scores.median().round(3).tolist(),
              "half", [int((d[f"E{j}"] <= d.E0 / 2).sum()) for j in (2, 9)])


if __name__ == "__main__":
    main()
