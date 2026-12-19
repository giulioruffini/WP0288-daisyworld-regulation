"""Compare the tenth reading with the speed of response to a new step on separate copies."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src" / "daisyworld"))
import switch as sw
from binary import BAND, BLOCK, HIGH, LOW, M, enter

BASE = sw.HERE / "data" / "gray"
PROBES = (1, 64, 256)


def probe(a, seed):
    """Median of six paired RMS errors at onset and after two and nine completed updates."""
    errors = np.empty((6, 2, 10))
    for rep in range(6):
        x = a.copy()
        prep = np.random.default_rng([288, seed, 52088, rep])
        for _ in range(10):
            if sw.update(x, sw.L0, prep, False) is None:
                raise RuntimeError("Stopped during step preparation")
        for d, ratio in enumerate((0.88, 1.12)):
            y = x.copy()
            rng = np.random.default_rng([288, seed, 52089, rep])
            level = sw.L0 * ratio
            for t in range(10):
                errors[rep, d, t] = (sw.S*level*(1-y.mean())/sw.SIG)**.25 - sw.TOPT
                if t < 9 and sw.update(y, level, rng, False) is None:
                    raise RuntimeError("Stopped during the step test")
    typical = np.median(np.sqrt(np.mean(errors**2, axis=1)), axis=0)
    return typical[[0, 2, 9]]


def run(name):
    arm, suffix = name.split("_")
    seed = int(suffix)
    with np.load(BASE / "trajectories.npz") as z:
        start = enter(z[name + "_population"], seed)
    with np.load(BASE / "binary.npz") as z:
        word = z[name + "_bits"].astype(bool).ravel()
        ref_A, ref_T = z[name + "_A"], z[name + "_T"]
    assert len(word) == M and ref_A.shape == (M, BLOCK)
    key = [288, 20261219, 74701, {"gradual": 1, "late": 2}[arm], seed]
    sources = np.random.SeedSequence(key).spawn(2)
    fresh = np.random.default_rng(sources[0]).integers(0, 2, M).astype(bool)
    rows = []
    obs = np.empty((2, M, 3))
    for i, bits in enumerate((word, fresh)):
        rng = np.random.default_rng([20261216, seed, 2] if i == 0 else sources[1])
        a = start.copy()
        for j, level in enumerate(np.where(bits, HIGH, LOW)):
            for t in range(BLOCK):
                if i == 0:
                    assert a.mean() == ref_A[j, t]
                if t == BLOCK-1:
                    # Save before replacement ten. A separate copy receives the new challenge.
                    obs[i, j, :2] = bits[j], a.mean()
                    if i == 0 and j+1 in PROBES:
                        err0, err2, err9 = probe(a, seed)
                        rows.append(dict(history=name, interval=j+1, variance=a.var(),
                                         two_peaks=int(sw.distribution(a)[0] > .35),
                                         onset=err0, two=err2, nine=err9))
                temperature = sw.update(a, level, rng, True)
                if temperature is None:
                    raise RuntimeError((name, i, j, t))
                if i == 0:
                    assert temperature == ref_T[j, t]
            obs[i, j, 2] = temperature
    return rows, obs


def check(folder):
    df = pd.read_csv(folder/"probes.csv")
    assert set(df.interval) == set(PROBES)
    df["half_two"] = 2*df.two <= df.onset
    df["half_nine"] = 2*df.nine <= df.onset
    g = df.groupby("interval")
    assert (g.size() == 108).all() and (g.history.nunique() == 108).all()
    assert g.half_two.sum().tolist() == [108, 32, 0]
    assert g.half_nine.sum().tolist() == [108, 108, 106]
    assert g.two_peaks.sum().tolist() == [108, 107, 81]
    assert g.two.median().round(2).tolist() == [1.46, 4.71, 6.62]
    print(g[["onset", "two", "nine", "variance"]].median())
    print(g[["half_two", "half_nine", "two_peaks"]].sum())
    with np.load(folder/"endpoints.npz") as z:
        assert set(z.files) == set(df.history)
        names = sorted(z.files)
        data = np.array([z[x] for x in names])
    assert data.shape == (108, 2, M, 3)
    b, a, t = np.moveaxis(data, -1, 0)
    assert np.array_equal(a > sw.OPT, b)
    np.testing.assert_allclose(t, (sw.S*np.where(b, HIGH, LOW)*(1-a)/sw.SIG)**.25,
                               rtol=0., atol=1e-10)
    assert [len(np.unique(b[:, k], axis=0)) for k in (0, 1)] == [84, 108]
    events = np.argwhere(np.abs(t - sw.TOPT) > BAND)
    assert events.shape == (1, 3)
    i, test, j = events[0]
    assert (names[i], test, j+1, b[i, test, j]) == ("gradual_20", 1, 250, 0)
    print("Only miss in either series", names[i], test, j+1, t[i, test, j]-sw.TOPT, "K")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Draw fresh observations into a new directory.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
        with (BASE / "binary.csv").open() as stream:
            names = [s["history"] + "_" + s["seed"] for s in csv.DictReader(stream)]
        assert len(set(names)) == len(names) == 108
        with ProcessPoolExecutor(args.workers) as pool:
            result = list(pool.map(run, names))
        pd.DataFrame([row for rows, _ in result for row in rows]).to_csv(
            args.out/"probes.csv", index=False, mode="x")
        np.savez_compressed(args.out/"endpoints.npz",
                            **{name: obs for name, (_, obs) in zip(names, result, strict=True)})
    check(args.out or HERE/"data")
