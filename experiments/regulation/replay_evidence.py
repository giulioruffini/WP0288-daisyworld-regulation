"""Verify WP0288 measurements on the original histories and random streams.

With --write, save evidence only to the chosen output directory. By default
the program compares every generated row with the saved tables. All source
modules and input data come from one commit of the paper companion.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import sys

import numpy as np
import pandas as pd

import cohorts as archive

HERE = Path(__file__).resolve().parent
MODS = ("src/daisyworld/switch.py", "src/daisyworld/rechallenge.py",
        "experiments/local_cooling/pairing.py", "experiments/regions/planet.py")
CHECKS = (0, 1, 2, 9)
MIN_WEIGHT = 1e-9
TARGET = 295.5
SIGNS = (-1, 1)


def setup(folder, args):
    global sw, pairing, planet, match_mean
    archive.args = args
    sys.path.insert(0, str(folder))
    import switch as sw
    import pairing
    import planet
    from rechallenge import match_mean
    for module in sw, pairing, planet:
        assert Path(module.__file__).parent == Path(folder)
    assert sw.TOPT == TARGET and sw.N == 8000 and sw.D == 800
    assert sw.L0 == 1.26 and sw.PERIOD == 30 and sw.MUT == .008


def check(x, y, tol=1e-12):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol, equal_nan=True)


def frame_output(frame, filename, args):
    """Compare canonical CSV rather than compressed headers."""
    path = args.out / filename
    data = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    if args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(data, mtime=0) if filename.endswith(".gz") else data)
    else:
        stored = gzip.decompress(path.read_bytes()) if filename.endswith(".gz") else path.read_bytes()
        assert stored == data, filename
    print(filename, len(frame), "rows", sha256(data).hexdigest()[:16], flush=True)


def two_sign_error(traces):
    x = np.asarray(traces)
    assert x.shape[0] == 2
    return np.sqrt(np.mean((x - TARGET) ** 2, axis=0))


def digest(a):
    return sha256(a.astype("<f8").tobytes()).hexdigest()


def optical_run(job):
    """Continue the archived reassignments after their two measured updates."""
    seed, source = job
    u0 = pairing.prepared(source, seed, 52088)
    obs, first, control = [], {}, []
    for trial, mode, a0 in pairing.assignments(u0, seed, 4401):
        assert np.array_equal(np.sort(a0), np.sort(u0))
        for sign in SIGNS:
            level = sw.L0 * (1 + sign * .12)
            rng = np.random.default_rng([288, seed, 52089])
            a, u = a0.copy(), u0.copy()
            record = dict(seed=seed, pairing=mode, trial=trial, sign=sign,
                          first_ineligible_at=None)
            for i in range(10):
                # The actual state exists after i completed replacements,
                # even if no parent can supply replacement i + 1.
                t = pairing.temperature(a.mean(), level)
                record[f"T{i}"] = t
                w = np.maximum(0., 1 - sw.K * (t + sw.Q * (u.mean() - u) - TARGET)**2)
                total = w.sum()
                if mode == "original":
                    assert np.array_equal(a, u)
                    control.append(dict(seed=seed, sign=sign, step=i, T=t,
                                        fingerprint=digest(a) if i < 3 else ""))
                if total < MIN_WEIGHT:
                    assert not w.any()  # In these interruptions all weights reach zero.
                    record["first_ineligible_at"] = i
                    break
                if i == 9:
                    break
                dead = rng.choice(sw.N, sw.D, replace=False)
                parents = rng.choice(sw.N, sw.D, p=w / total)
                rng.normal(0., sw.MUT, sw.D)  # Match the unused draws.
                if i == 0:
                    if mode == "original":
                        first[sign] = dead, parents, t
                    sites, same_parents, t_reference = first[sign]
                    assert np.array_equal(dead, sites)
                    assert np.array_equal(parents, same_parents)
                    assert abs(t - t_reference) < 1e-12
                a[dead], u[dead] = a[parents], u[parents]
            obs.append(record)
    return obs, control


def optical(seeds, pool, args):
    obs, control = [], []
    with np.load(archive.blob(archive.GRAY_FILES + "trajectories.npz")) as data:
        jobs = [(s, data[f"gradual_{s}_population"]) for s in seeds]
    for rows, base in pool.map(optical_run, jobs):
        obs.extend(rows)
        control.extend(base)
    df = pd.DataFrame(obs)
    df["first_ineligible_at"] = df.first_ineligible_at.astype("Int64")
    assert len(df) == 83 * 26 * 2
    assert not df.duplicated(["seed","pairing","trial","sign"]).any()
    assert df.first_ineligible_at.dropna().ge(2).all()
    # The published feedback experiment supplies the full unaltered traces.
    key = ["seed","sign","step"]
    ref = archive.experiment("controls/data/consequence.csv").query(
        'signal == "closed" and step <= 9').set_index(key).sort_index()
    base = pd.DataFrame(control).set_index(key).sort_index()
    assert base.index.equals(ref.index)
    check(base["T"], ref["T"])
    assert base.fingerprint.equals(ref.fingerprint.fillna(""))
    k = ["seed", "pairing", "trial"]
    temperatures = [f"T{i}" for i in range(10)]
    assert df.groupby(k).sign.nunique().eq(2).all()
    # Addition in two disjoint sign tables propagates a missing branch.
    values = df.set_index(k + ["sign"])[temperatures]
    rms = np.sqrt(((values.xs(-1, level="sign") - TARGET)**2 +
                   (values.xs(1, level="sign") - TARGET)**2) / 2).sort_index()
    old = archive.experiment("local_cooling/data/steps.csv").set_index(k).sort_index()
    assert old.index.equals(rms.index)
    check(rms[["T0","T1","T2"]], old[["initial","after_one","after_two"]])
    for step in CHECKS:
        assert len(df.loc[df[f"T{step}"].notna()]) == int(
            df.first_ineligible_at.fillna(10).ge(step).sum())
    for name in ("original","random","reversed"):
        series = rms.xs(name, level="pairing")
        n = 24 if name == "random" else 1
        assert series.groupby(level="seed").size().eq(n).all()
        group = series.groupby(level="seed")
        per = group.median().where(group.count().eq(n))
        print(name, "complete populations and all-assignment medians at 0,1,2,9",
              [(int(per[f"T{i}"].count()), round(float(per[f"T{i}"].median()), 6))
               if per[f"T{i}"].notna().any() else (0, None) for i in CHECKS])
        print("  jointly observed at 9", int(series.T9.notna().sum()), "/", len(series))
    assert df.loc[df.pairing != "reversed","first_ineligible_at"].isna().all()
    reversed_rows = df[df.pairing == "reversed"]
    assert reversed_rows.first_ineligible_at.notna().all()
    assert reversed_rows.groupby(["sign","first_ineligible_at"]).size().to_dict() == {
        (-1,3):83, (1,4):44, (1,5):39}
    print("first ineligible state by sign (-1 dim, 1 bright, 10 means none through 9)")
    print(pd.crosstab([df.pairing,df.sign], df.first_ineligible_at.fillna(10)))
    frame_output(df, "optical_trials.csv.gz", args)


def step_probe(population, seed, stage, lifetime):
    """Stop the copy if a preparation or test update has no eligible parent."""
    state = population.copy()
    row = dict(seed=seed, stage=stage, lifetime=lifetime, prep=0,
               split=int(sw.distribution(state)[0] > .35))
    rng = np.random.default_rng([288, seed, 52088])
    for _ in range(10):
        if sw.update(state, sw.L0, rng, False) is None:
            return row
        row["prep"] += 1
    row["split_after_prep"] = int(sw.distribution(state)[0] > .35)
    temps = []
    for sign, label in zip(SIGNS, ("dim", "bright")):
        x = state.copy()
        level = sw.L0 * (1 + sign * .12)
        rng = np.random.default_rng([288, seed, 52089])
        readings = []
        for i in range(10):
            t = sw.update(x, level, rng, False)
            if t is None:
                break
            readings.append(t)
        row[label + "_readings"] = len(readings)
        temps.append(readings + [np.nan] * (10 - len(readings)))
    err = two_sign_error(temps)
    row.update({f"E{i}": value for i, value in enumerate(err)})
    return row


def replay_start(job):
    """Reconstruct both schedules, testing only the original gradual completers."""
    seed, history, should_finish = job
    tests = []
    take = should_finish and history == "gradual"

    def visit(t, a):
        if take and t % sw.PERIOD == 0:
            tests.append(step_probe(a, seed, "exposure", t // 10))

    a, levels, _, _, _, stop = sw.start(seed, history, identical=True, observe=visit)
    assert (a is not None) == should_finish
    record = dict(seed=seed, history=history, exposure_updates=stop,
                  exposure_first_missed=None if should_finish else stop + 1,
                  replay_updates=None, replay_first_missed=None)
    if a is None:
        return record, tests, None
    h = digest(a)
    visit(stop, a)
    # Mutations remain active in the parent population throughout withdrawal.
    rng = np.random.default_rng([288, seed, 202])
    for t in range(sw.LENGTH + 1):
        if take and t % sw.PERIOD == 0:
            tests.append(step_probe(a, seed, "withdrawal", t // 10))
        if t < sw.LENGTH:
            assert sw.update(a, sw.L0, rng, True) is not None
    rng = np.random.default_rng([288, seed, 203])
    record["replay_updates"] = len(levels)
    for i, light in enumerate(levels):
        if sw.update(a, light, rng, True) is None:
            record.update(replay_updates=i, replay_first_missed=i + 1)
            break
    return record, tests, h


def acquisition(status, pool, args):
    rows, histories = [], []
    jobs = [(s.seed, s.history, bool(s.established)) for s in status.itertuples()]
    order = ["seed","history"]
    ref = status.set_index(order)
    for i, (record, probes, fingerprint) in enumerate(pool.map(replay_start, jobs), 1):
        src = ref.loc[(record["seed"], record["history"])]
        assert src.steps == record["exposure_updates"]
        if fingerprint is not None:
            assert src.sha256 == fingerprint
        rows.extend(probes)
        histories.append(record)
        if i % 50 == 0:
            print("Exposure histories verified", i, flush=True)
    records = pd.DataFrame(histories).sort_values(order)
    for col in records.columns[2:]:
        records[col] = records[col].astype("Int64")
    again = archive.table(archive.GRAY_FILES + "outcomes.csv").query('arm == "restore"')
    compare = records.merge(again[order + ["steps","complete"]], on=order, validate="1:1")
    assert len(compare) == 108
    assert (compare.replay_updates == compare.steps).all()
    assert compare.replay_first_missed.isna().eq(compare.complete.eq(1)).all()
    assert records.groupby("history").replay_first_missed.count().to_dict() == {"gradual":5, "late":5}
    print("Exposure and return, interrupted counts (unreached returns excluded)")
    print(records.groupby("history")[["exposure_first_missed","replay_first_missed"]].count())
    df = pd.DataFrame(rows)
    counts = df.loc[df.prep == 10, ["dim_readings","bright_readings"]]
    assert counts.eq(10).all().all()
    dates = ["seed", "lifetime"]
    x = df[df.stage == "exposure"].set_index(dates).sort_index()
    old = archive.experiment("fast_cycles/data/intact.csv").query('condition == "training"').copy()
    old["lifetime"] = old.time // 10
    old = old.set_index(dates).sort_index()
    assert x.index.equals(old.index) and len(x) == 83 * 47
    np.testing.assert_array_equal(x.prep, old.settling)
    check(x.split_after_prep, old.split)
    for i in range(10):
        check(x[f"E{i}"], old[f"error{i}"])
    peak = archive.experiment("fast_cycles/data/learning.csv")
    peak["lifetime"] = peak.time // 10
    peak = peak.set_index(dates).sort_index()
    assert peak.index.equals(x.index)
    np.testing.assert_array_equal(x.split, peak.split)
    missing = x[x.prep < 10]
    assert len(missing) == 4 and missing.prep.eq(0).all()
    print("Preparation failed before update 1 at (seed, exposure cycle)",
          [(s, day // 3) for s, day in missing.index])
    for cycle in (17, 26, 46):
        t = x.xs(cycle * 3, level="lifetime")
        assert len(t) == 83 and t.prep.eq(10).all()
        print("Cycle", cycle, "halved at 2 and 9",
              [(2 * t[f"E{i}"] <= t.E0).sum().item() for i in (2,9)],
              "medians", t[["E0","E1","E2","E9"]].median().round(4).to_list())
    y = df[df.stage == "withdrawal"].set_index(dates).sort_index()
    prior = archive.experiment("fast_cycles/data/withdrawal.csv.gz").rename(columns={"age":"lifetime"})
    prior = prior.set_index(dates).sort_index()
    assert y.index.equals(prior.index) and len(y) == 83 * 121
    assert y.prep.eq(10).all() and (y.split == prior.split).all()
    check(y[["E0","E2"]], prior[["initial","after"]])
    check(x.xs(138,level="lifetime")[[f"E{i}" for i in CHECKS]],
          y.xs(0,level="lifetime")[[f"E{i}" for i in CHECKS]])
    for day in (0, 36, 60, 144, 360):
        z = y.xs(day,level="lifetime")
        print("Withdrawal", day, "lifetimes, halved at 2 and 9",
              [(2 * z[f"E{i}"] <= z.E0).sum().item() for i in (2,9)],
              "medians", z[["E0","E1","E2","E9"]].median().round(4).to_list())
    frame_output(records, "interruptions.csv", args)
    keep = ["seed","stage","lifetime","prep","split","split_after_prep",
            "dim_readings","bright_readings"] + [f"E{i}" for i in CHECKS]
    frame_output(df[keep], "lifetimes.csv.gz", args)


def transfer_pair(job):
    """Recover the intermediate readings of the exact 48 matched trials per arm."""
    seed, exposed, unexposed = job
    sizes = np.random.default_rng([288, seed, 4711]).uniform(.08, .16, 16)
    records = []
    for history, source in [("gradual", exposed), ("weather", unexposed)]:
        rng = np.random.default_rng([288, seed, 202])
        a = source.copy()
        for _ in range(3):
            assert sw.update(a, sw.L0, rng, True) is not None
        a, _ = match_mean(a)
        assert abs(a.mean() - sw.OPT) < 1e-12
        for draw, magnitude in enumerate(sizes):
            for probe, d in zip(("dim","bright","steady"), (-magnitude,magnitude,0.)):
                rng = np.random.default_rng([288, seed, 4712, draw])
                x = a.copy()
                ts = [sw.update(x, sw.L0 * (1 + d), rng, False) for _ in range(10)]
                assert None not in ts
                records.append(dict(seed=seed, history=history, draw=draw, probe=probe,
                                    change=d, **{f"T{i}":ts[i] for i in CHECKS}))
    return records


def transfer(seeds, pool, args):
    source = archive.table("src/daisyworld/data/founders.csv").query('founder == "identical"')
    assert set(source.query('arm == "gradual" and complete == 1').seed) == set(seeds)
    assert source.query('arm == "weather" and complete == 1').seed.nunique() == 100
    with np.load(archive.blob("src/daisyworld/data/founders.npz")) as data:
        pairs = [(s, data[f"identical_gradual_{s}_population"],
                  data[f"identical_weather_{s}_population"]) for s in seeds]
    rows = pd.DataFrame([row for block in pool.map(transfer_pair, pairs) for row in block])
    key = ["seed","history","draw","probe"]
    old = archive.experiment("paired/data/trials.csv.gz").query("matched == 1").set_index(key).sort_index()
    new = rows.set_index(key).sort_index()
    assert len(new) == 83 * 2 * 48 and new.index.is_unique and new.index.equals(old.index)
    assert old.completed.eq(10).all()
    check(new[["change","T0","T9"]], old[["change","first","tenth"]])
    for probe, keep in [("new changes", rows.change != 0), ("unchanged", rows.change == 0)]:
        x = rows[keep]
        keys = [x.seed, x.history]
        errors = np.sqrt(((x[[f"T{i}" for i in CHECKS]] - TARGET)**2).groupby(keys).mean())
        print(probe, "median transfer errors for the 83 pairs")
        print(errors.groupby(level="history").median().round(4))
        for t in (2,9):
            scores = errors[f"T{t}"].unstack()
            print(t, "updates, smaller error after cycles",
                  int((scores.gradual < scores.weather).sum()), "of",len(scores))
        if probe == "new changes":
            other = archive.experiment("learning/data/matched.csv.gz").query(
                "lifetime == 138").set_index("seed").loc[seeds]
            check(other[[f"step{i}" for i in CHECKS]], errors.xs("gradual",level="history"))
    frame_output(rows, "matched_transfer.csv.gz", args)


def local_trial(state, seed, stage):
    """Recover the same regional light trials, retaining their full traces."""
    xs = np.concatenate(state)
    mean = xs.mean()
    within = sum(len(a) * a.var() for a in state) / sw.N
    regional = sum(len(a) * (a.mean() - mean)**2 for a in state) / sw.N
    assert abs(xs.var() - within - regional) < 1e-13
    traces = []
    for sign in SIGNS:
        y = [a.copy() for a in state]
        rng = planet.streams(seed, 805)
        level = sw.L0 * (1 + sign * .12)
        readings = []
        for i in range(10):
            readings.append(planet.temperature(planet.state(y), level))
            assert planet.update(y, rng, level, climate="shared", mutate=False) == 0
        traces.append(readings)
    rms = two_sign_error(traces)
    return dict(seed=seed, stage=stage, mean=mean, within=within, total=xs.var(),
                **{f"E{i}":rms[i] for i in CHECKS})


def regional_run(job):
    seed, pauses = job
    x, observed, _ = planet.expose(seed, "shared")
    assert pauses == observed
    # The archived mixing comparison uses both uninterrupted batches.
    if pauses:
        return []
    y, wait = planet.prepare(x,seed,"shared")
    assert wait == 0
    rows = [local_trial(y,seed,"cycles")]
    rng = planet.streams(seed, 2)
    for i in range(360):
        assert planet.update(x, rng, sw.L0, climate="shared", mutate=True) == 0
    y, wait = planet.prepare(x,seed,"shared")
    assert wait == 0
    rows.append(local_trial(y,seed,"steady"))
    a = np.concatenate(y)
    shuffled = np.random.default_rng([288,7641,seed]).permutation(a)
    assert np.array_equal(np.sort(a), np.sort(shuffled))
    other = np.split(shuffled, [planet.SIZES[0]])
    rows.append(local_trial(other,seed,"mixed"))
    assert abs(rows[1]["E0"] - rows[2]["E0"]) < 1e-11
    return rows


def regional(pool, args):
    episodes = archive.experiment("regions/data/episodes.csv").query(
        'date == "cycles" and climate == "shared" and batch in ["first","repeat"]'
    ).set_index("seed").sort_index()
    assert len(episodes) == 200 and episodes.index.is_unique
    jobs = list(episodes.exposure_wait.items())
    data = pd.DataFrame([row for rows in pool.map(regional_run, jobs) for row in rows])
    assert len(data) == 132 * 3 and not data.duplicated(["seed","stage"]).any()
    data["batch"] = data.seed.map(episodes.batch)
    ref = archive.experiment("competition/data/regions.csv").query(
        'rule == "mutation" and reference == "regional" and time in (0,360)')
    for stage, date in (("cycles",0), ("steady",360), ("mixed",360)):
        x = data[data.stage == stage].set_index("seed").sort_index()
        y = ref[ref.time == date].set_index("seed").sort_index()
        assert x.index.equals(y.index)
        check(x.E0, y.initial, 1e-11)
        check(x.total, y.variance)
        if stage == "mixed":
            check(x.E2, y.mixed_two)
        else:
            check(x.within, y.within)
            check(x.E1, y.one)
            check(x.E2, y.two)
        print(stage, "pooled and separate batches, regional step scores")
        for group in ("first", "repeat", "both"):
            a = x if group == "both" else x[x.batch == group]
            print(group, len(a), "halved at 2 and 9",
                  [int((2 * a[f"E{i}"] <= a.E0).sum()) for i in (2,9)],
                  "medians", a[["E0","E1","E2","E9"]].median().round(4).to_list())
    frame_output(data, "regional_steps.csv", args)


def survey_run(job):
    """Locate a missing observation in an archived two-update survey probe."""
    period, seed, end = job
    assert end == ((8000 + period - 1) // period + 20) * period
    n = 6000
    d = n // 10
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(sw.OPT, .02, n), 0, 1)
    t = np.arange(end)
    levels = sw.L0 + .625 * np.minimum(1.,t/3600) * np.sin(2*np.pi*t/period)

    def advance(x, level, g, mutate):
        mean = x.mean()
        temp = pairing.temperature(mean, level)
        weights = np.maximum(0., 1 - sw.K * (temp + sw.Q * (mean - x) - TARGET)**2)
        total = weights.sum()
        if total < MIN_WEIGHT:
            return False
        deaths = g.choice(n, d, replace=False)
        parents = g.choice(n, d, p=weights/total)
        noise = g.normal(0, sw.MUT, d)
        x[deaths] = np.clip(x[parents] + noise, 0, 1) if mutate else x[parents]
        return True

    for level in levels:
        assert advance(a, level, rng, True)
    row = dict(period=period, seed=seed, mean=a.mean(), sd=a.std(),
               prep=0, measured=0, failure="", first_failed_update=None,
               initial=np.nan, one=np.nan, two=np.nan)
    draws = np.random.default_rng([288, seed, 52088])
    for step in range(10):
        if not advance(a, sw.L0, draws, False):
            row.update(failure="preparation", first_failed_update=step + 1)
            return row
        row["prep"] += 1
    traces = []
    for sign, branch in zip(SIGNS, ("dim", "bright")):
        x = a.copy()
        level = sw.L0 * (1 + sign * .12)
        draws = np.random.default_rng([288, seed, 52089])
        readings = [pairing.temperature(x.mean(), level)]
        for step in range(2):
            if not advance(x, level, draws, False):
                # scale.probe returned immediately on its first failed branch.
                row.update(failure=branch, first_failed_update=step + 1)
                return row
            readings.append(pairing.temperature(x.mean(), level))
        traces.append(readings)
    onset, one, two = two_sign_error(traces)
    row.update(measured=1, initial=onset, one=one, two=two)
    return row


def survey(pool, args):
    ref = archive.experiment("controls/data/long.csv")
    assert len(ref) == 240 and ref.stopped.eq(ref.updates).all()
    jobs = list(ref[["period","seed","updates"]].itertuples(index=False,name=None))
    log = []
    for i, row in enumerate(pool.map(survey_run, jobs), 1):
        log.append(row)
        if i % 40 == 0:
            print("Extended survey histories checked", i, flush=True)
    data = pd.DataFrame(log)
    assert data[["period","seed"]].equals(ref[["period","seed"]])
    for col in ("mean","sd","measured","initial","one","two"):
        check(data[col], ref[col])
    data["first_failed_update"] = data.first_failed_update.astype("Int64")
    print("First missing measurement in the extended survey")
    print(pd.crosstab(data.period, data.failure.replace("", "measured")))
    print(pd.crosstab(data.failure, data.first_failed_update))
    frame_output(data,"survey_tests.csv",args)


def main():
    if not __debug__:
        raise RuntimeError("Run with verification enabled (without -O).")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("check", choices=["all", "optical", "acquisition", "transfer", "regions", "survey"],
                        default="all", nargs="?")
    args = parser.parse_args()
    archive.args = args
    status = archive.table(archive.GRAY_FILES + "status.csv")
    seeds = sorted(status.query('history == "gradual" and established == 1').seed)
    assert len(seeds) == 83
    with TemporaryDirectory() as temp:
        for path in MODS:
            (Path(temp) / Path(path).name).write_bytes(archive.blob(path).read())
        setup(temp, args)
        with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(temp, args)) as pool:
            if args.check in ("all", "optical"):
                optical(seeds, pool, args)
            if args.check in ("all", "acquisition"):
                acquisition(status, pool, args)
            if args.check in ("all", "transfer"):
                transfer(seeds, pool, args)
            if args.check in ("all", "regions"):
                regional(pool, args)
            if args.check in ("all", "survey"):
                survey(pool, args)


if __name__ == "__main__":
    main()
