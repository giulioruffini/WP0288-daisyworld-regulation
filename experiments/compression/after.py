"""One-cycle tests after 46 cycles of evolution under periodic or noisy sunlight.

Reproduce the original smooth trials at every test phase. Carry the correlated
fluctuations forward in the noisy trials. Stop at the first missed replacement.
No population that stopped during evolution enters any phase trial.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from gzip import compress
from pathlib import Path
import numpy as np
import pandas as pd

import compare

MODES = {"closed": ("closed", "separate"), "separate": ("closed", "separate"),
         "inherited": ("closed",)}


def setup(repo):
    global replay, sw, rule
    replay = compare.companion(repo)[0]
    sw = replay.sw
    from coupled import rule
    assert (sw.N, sw.D, sw.PERIOD, sw.L0, sw.TOPT) == (8000, 800, 30, 1.26, 295.5)


def continuation(seed, series, levels):
    """Continue the same weather process. All test phases share one timeline."""
    rng = np.random.default_rng(seed)
    rng.normal(sw.OPT, .02, sw.N)
    eta = sw.weather(rng.normal(size=1380), None)
    future = np.random.default_rng([288, seed, 60223]).normal(size=30)
    extra = sw.weather(future, eta[-1])
    t = np.arange(1380)
    base = sw.L0 + .36 * np.clip(t/840, 0, 1) * np.sin(2*np.pi*t/30)
    assert np.array_equal(base * (1 + (series == "fresh") * eta), levels)
    cycle = sw.L0 + .36 * np.sin(2*np.pi*np.arange(30)/30)
    if series == "sine":
        # Exact periodic representation used for the trials in Table S2.
        return np.tile(cycle, 2)
    return np.r_[levels[-30:], cycle * (1 + extra)]


def population(row, mode, audit):
    """Retain the original post-replacement state at each phase of the last cycle."""
    seed = row["seed"]
    x, levels, rng = replay.starting(seed, "gradual", amplitude=.36, noisy=row["series"] == "fresh")
    assert replay.digest(levels) == row["light_sha256"] == audit["light_sha256"]
    saved = []
    reproduce = rule(mode) if mode != "inherited" else None
    for j, light in enumerate(levels):
        if mode == "inherited":
            vacancies = rng.choice(sw.N, sw.D, replace=False)
            rng.random(sw.D)
            x[vacancies] = np.clip(x[vacancies]+rng.normal(0., sw.MUT, sw.D), 0, 1)
        elif reproduce(x, light, rng, True) is None:
            assert mode == "separate" and j == row["first_miss"] == audit["isolated_completed_updates"]
            assert not saved and not audit["isolated_complete"]
            return [], levels
        if j >= 1350:
            saved.append(x.copy())
    assert len(saved) == 30
    expected = audit["inherited_sha256"] if mode == "inherited" else row["sha256"]
    assert replay.digest(x) == expected
    assert replay.digest(rng.random(8)) == row["draws_sha256"]
    return saved, levels


def trial(initial, phase, test, light, draws):
    a = initial.copy()
    record = []
    for step, (level, (vacant, u)) in enumerate(zip(light, draws)):
        actual = a.mean()
        temp = (sw.S*level*(1-actual)/sw.SIG)**.25
        ref = actual if test == "closed" else sw.OPT
        used = temp if test == "closed" else (sw.S*level*(1-ref)/sw.SIG)**.25
        local = used + sw.Q * (ref-a)
        w = np.maximum(0., 1 - sw.K*(local-sw.TOPT)**2)
        if w.sum() < 1.e-9:
            assert not np.any(w)
            break
        record.append(temp)
        cdf = np.cumsum(w/w.sum())
        parents = np.searchsorted(cdf/cdf[-1], u, side="right")
        a[vacant] = a[parents]
    n = len(record)
    error = np.sqrt(np.mean((np.array(record)-sw.TOPT)**2)) if n == 30 else np.nan
    fixed = np.sqrt(np.mean((compare.gray(sw, light) - sw.TOPT)**2))
    return dict(phase=phase, test=test, completed_updates=n, success=int(n == 30 and error < fixed),
                rms_K=error, gray_rms_K=fixed, end_sha256=replay.digest(a))


def family(job):
    row, off, audit = job
    series, seed = row["series"], row["seed"]
    out = []
    all_states = {}
    for mode in MODES:
        states, levels = population(off if mode == "separate" else row, mode, audit)
        if states:
            all_states[mode] = states
    timeline = continuation(seed, series, levels)
    for phase in range(1,31):
        light = timeline[phase:phase+30]
        assert len(light) == 30
        rng = np.random.default_rng([288, seed, phase, 60221])
        draws = [(rng.choice(sw.N, sw.D, replace=False), rng.random(sw.D)) for _ in range(30)]
        for mode, states in all_states.items():
            a = states[phase-1]
            for test in MODES[mode]:
                result = trial(a, phase, test, light, draws)
                out.append(dict(series=series, seed=seed, evolution=mode,
                                start_sha256=replay.digest(a), light_sha256=replay.digest(light), **result))
    return out


def check_smooth(trials, archive):
    keys = ["seed","phase","evolution","test"]
    old = pd.read_csv(archive)
    old = old[old.evolution.isin(["closed","separate"]) & old.test.isin(["closed","separate"])]
    new = trials.query("series=='sine' and evolution!='inherited'")
    both = new.merge(old, on=keys, validate="one_to_one")
    assert len(both) == len(new) == len(old) == 12000
    assert (both.start_sha256 == both.start).all()
    stops = both.miss1.map(lambda x: (int(x) & -int(x)).bit_length()-1 if x else 30)
    assert (both.completed_updates == stops).all()
    full = both[both.completed_updates.eq(30)]
    assert (full.end_sha256 == full.end1).all()
    assert np.allclose(full.rms1, full.rms_K, atol=1e-9, rtol=0.)
    print("All 12,000 original phase trials matched, including every first interruption.", flush=True)


def summarize(trials):
    for (series, evolution, test), group in trials.groupby(["series","evolution","test"]):
        counts = group.groupby("seed").success.agg(["sum","size"])
        assert counts["size"].eq(30).all()
        full = group.completed_updates.eq(30)
        assert np.array_equal(group.rms_K.isna(), ~full)
        yield dict(series=series, evolution=evolution, test=test, populations=len(counts),
                   trials=len(group), completed=int(full.sum()), success=group.success.sum(),
                   first_update_failure=group.completed_updates.eq(0).sum(),
                   median_success=counts["sum"].median(), min_success=counts["sum"].min(),
                   max_success=counts["sum"].max(), median_complete_rms_K=group.rms_K.median())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=compare.ROOT)
    parser.add_argument("--audit", type=Path, default=Path(__file__).parent / "data/interruptions.csv")
    parser.add_argument("--smooth", type=Path, default=compare.ROOT / "experiments/regulation/data/feedback_cycles.csv.gz")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    args.out.mkdir(parents=True, exist_ok=False)
    repo = args.repo.resolve()
    rows = pd.read_csv(repo/"experiments/temperature/data/histories.csv",float_precision="round_trip")
    rows = rows[rows.series.isin(["sine","fresh"]) & rows.signal.isin(["closed","separate"])]
    audit = pd.read_csv(args.audit).set_index(["series","seed"])
    jobs = []
    for key, group in rows.groupby(["series","seed"]):
        jobs.append((*group.sort_values("signal").to_dict("records"), audit.loc[key].to_dict()))
    assert len(jobs) == 200 and len(audit) == len(jobs)
    out = []
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(repo,)) as pool:
        for i, family_rows in enumerate(pool.map(family, jobs),1):
            out.extend(family_rows)
            if i % 25 == 0:
                print(f"Tested {i} of 200 families.", flush=True)
    trials = pd.DataFrame(out)
    assert trials.groupby(["series","seed","phase"]).light_sha256.nunique().eq(1).all()
    check_smooth(trials, args.smooth)
    summary = pd.DataFrame(summarize(trials))
    raw = trials.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    (args.out/"after.csv.gz").write_bytes(compress(raw, mtime=0))
    summary.to_csv(args.out/"after_summary.csv",index=False,float_format="%.12g",lineterminator="\n")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
