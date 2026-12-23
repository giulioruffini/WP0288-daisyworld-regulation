"""Replay the individual albedos for Figures 2C and 4A,B.

Compare both polarization tables in memory. Use --out to save a new copy.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "experiments/figures/data"
STUDY = ROOT / "experiments/regulation/data"


def features(a):
    """Use individual albedos before any rounding or pooling."""
    light = a >= .5
    p = light.mean()
    d = a[~light].mean() if p < 1 else np.nan
    l = a[light].mean() if p > 0 else np.nan
    if p == 0 or p == 1:
        return p, d, l, 0.
    pi = 2 * np.sqrt(p * (1 - p)) * (l - d)
    mean = a.mean()
    between = p * (l - mean) ** 2 + (1 - p) * (d - mean) ** 2
    assert 0 <= pi <= 1 and abs(pi ** 2 / 4 - between) < 1e-14
    return p, d, l, pi


def setup(repo):
    global replay, sw, rule
    sys.path.insert(0, str(repo / "experiments/controls"))
    import replay
    from coupled import rule
    sw = replay.sw
    assert sw.N == 8000 and sw.PERIOD == 30


def example(repo):
    """The census at time t follows 10t replacements of a tenth of the population."""
    rows, counts = [], []

    def record(j, a):
        if j % sw.PERIOD == 0:
            rows.append((j // 10, a.mean(), a.std(), *features(a), sw.distribution(a)[0]))
            counts.append(np.histogram(a, 100, (0, 1))[0])

    a, light, _, _, _, end = sw.start(7, "gradual", True, observe=record)
    assert end == 1380
    record(end, a)
    with np.load(repo / "src/daisyworld/data/gray/trajectories.npz") as archive:
        assert np.array_equal(a, archive["gradual_7_population"])
        original = np.concatenate([archive["gradual_7_initial"], archive["gradual_7_constant"][1:],
                                   archive["gradual_7_restore"][1:]])
    for stream, levels in [(202, np.full(3600, sw.L0)), (203, light)]:
        rng = np.random.default_rng([288, 7, stream])
        for level in levels:
            temperature = sw.update(a, level, rng, True)
            assert temperature is not None
            end += 1
            record(end, a)
    assert len(rows) == 213 and end == 6360 and np.array_equal(counts, original)
    table = pd.DataFrame(rows, columns="time A sd fraction_light dark light pi depth".split())
    by_time = table.set_index("time")
    fast = repo / "experiments/fast_cycles/data"
    learning = pd.read_csv(fast / "learning.csv").query("seed == 7")
    steady = pd.read_csv(fast / "withdrawal.csv.gz").query("seed == 7")
    for run, times in [(learning, learning.time / 10), (steady, 138 + steady.age)]:
        np.testing.assert_allclose(by_time.loc[times].pi, run.pol, atol=2e-13, rtol=0.)
    print("Figure 2C matches all 213 census histograms.", flush=True)
    return table


def one_history(row):
    """Measure Pi for each of the 30 states contributing to a histogram column."""
    signal = row["signal"]
    a, levels, rng = replay.starting(row["seed"], "gradual", amplitude=.36, noisy=False)
    assert replay.digest(levels) == row["light_sha256"]
    update = rule(signal)
    hist = np.zeros((46, 100), dtype=np.int64)
    values = np.empty((46, sw.PERIOD))
    for j, level in enumerate(levels):
        cycle, phase = divmod(j, sw.PERIOD)
        values[cycle, phase] = features(a)[-1]
        hist[cycle] += np.bincount(np.minimum((100 * a).astype(int), 99), minlength=100)
        temperature = update(a, level, rng, True)
        assert temperature is not None
    assert replay.digest(a) == row["sha256"]
    assert replay.digest(rng.random(8)) == row["draws_sha256"]
    return signal, row["seed"], hist, values


def comparison(repo, workers):
    runs = pd.read_csv(repo / "experiments/temperature/data/histories.csv")
    runs = runs[runs.series.eq("sine") & runs.signal.isin(["closed", "separate"])]
    assert len(runs) == 200 and runs.strict.eq(1).all() and runs.amplitude.eq(.36).all()
    assert runs.groupby("seed").light_sha256.nunique().eq(1).all()
    archived = pd.read_csv(STUDY / "shade_cycles.csv")
    surfaces = ("closed", "separate")
    bins = {s: np.zeros((46, 100), dtype=np.int64) for s in surfaces}
    series = {s: {} for s in surfaces}
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(repo,)) as pool:
        for signal, seed, hist, values in pool.map(one_history, runs.to_dict("records")):
            bins[signal] += hist
            series[signal][seed] = values
    rows = []
    for signal in surfaces:
        cols = archived[archived.evolution.eq(signal)].sort_values("cycle")
        assert np.array_equal(bins[signal], cols.iloc[:, 2:].to_numpy())
        assert set(series[signal]) == set(range(12001, 12101))
        # Average over phases within a population before taking quantiles across populations.
        means = np.array([a.mean(axis=1) for a in series[signal].values()])
        for j, (lo, med, hi) in enumerate(np.quantile(means, [.1, .5, .9], axis=0).T, 1):
            rows.append((signal, j, lo, med, hi))
    for seed, a in series["closed"].items():
        assert np.all(series["separate"][seed][-1] > a[-1])
    print("Figure 4 matches all 92 histogram columns and all 3,000 final-cycle comparisons.")
    return pd.DataFrame(rows, columns=["evolution", "cycle", "p10", "pi", "p90"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, help="Also write verified tables to a new directory")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    repo = args.repo.resolve()
    sys.path.append(str(ROOT / "src/daisyworld"))
    from integrity import check_model
    from tables import check_csv_bytes
    check_model(repo)
    assert features(np.array([0., 1.]))[-1] == 1.
    assert features(np.ones(4))[-1] == features(np.zeros(4))[-1] == 0.
    setup(repo)
    tables = {"seed7": example(repo), "cycles": comparison(repo, args.workers)}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        file = f"polarization_{name}.csv"
        raw = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        check_csv_bytes(INPUTS / file, raw)
        if args.out:
            (args.out / file).write_bytes(raw)
        print(file, len(table), "rows verified.")


if __name__ == "__main__":
    main()
