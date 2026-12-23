"""Trace the main and regional populations from founders to each comparison.

The default checks the two registers without changing them.
Use --out to write new copies to a separate directory.
"""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.append(str(PROJECT / "src/daisyworld"))
from integrity import checked_bytes
OPTIMUM = 295.5
BAND = 0.5 / np.sqrt(0.003265)
GRAY = 1 - 5.67e-8 * OPTIMUM ** 4 / (917 * 1.26)
GRAY_FILES = "src/daisyworld/data/gray/"


def blob(name):
    return BytesIO(checked_bytes(args.repo, name))


def table(name):
    return pd.read_csv(blob(name), compression="gzip" if name.endswith(".gz") else None)


def experiment(name):
    return table("experiments/" + name)


def output(data, name):
    buf = data.to_csv(index=False, float_format="%.8f", lineterminator="\n")
    dest = (args.out or HERE) / name
    if args.out:
        dest.write_text(buf)
    else:
        assert dest.read_text() == buf, dest
    print(name, len(data), "starts")


def main_exposure():
    trials = table(GRAY_FILES + "status.csv")
    assert len(trials) == 200 and not trials.duplicated(["history", "seed"]).any()
    success = trials.pivot(index="seed", columns="history", values="established")
    assert success.shape == (100, 2) and success.notna().all().all()
    assert success.sum().to_dict() == {"gradual": 83, "late": 25}
    assert (success.sum(axis=1) == 2).sum() == 24
    assert (success.sum(axis=1) >= 1).sum() == 84
    assert trials.established.eq(1).equals(trials.steps.eq(1380))
    seeds = success.index[success.gradual == 1]
    result = trials[["history", "seed", "steps", "established"]].copy()
    result["first_failed_update"] = (trials.steps + 1).where(trials.established == 0).astype("Int64")
    result.rename(columns={"steps": "updates_completed", "established": "completed"}, inplace=True)
    again = table(GRAY_FILES + "outcomes.csv").query('arm == "restore"')
    assert again.groupby("history").complete.sum().to_dict() == {"gradual": 78, "late": 20}
    result = result.merge(again[["history", "seed", "complete"]].rename(
        columns={"complete":"replay_completed"}), how="left", validate="1:1")
    assert result.replay_completed.notna().equals(result.completed.eq(1))
    result["replay_completed"] = result.replay_completed.astype("Int64")
    repeats = experiment("fast_cycles/data/gray_cycles.csv").query(
        'amplitude == .63 and weather == 1 and rise == 840')
    assert repeats.groupby("period").completed.agg(["sum", "size"]).values.tolist() == [
        [0, 100], [0, 100], [83, 100]]
    assert sorted(repeats.period.unique()) == [5, 10, 30]
    thirty = repeats[repeats.period == 30].set_index("seed")
    same = result.query('history == "gradual"').set_index("seed")
    assert (thirty.steps == same.loc[thirty.index, "updates_completed"]).all()
    assert set(thirty.index[thirty.completed == 1]) == set(seeds)
    assert thirty.passed.sum() == thirty.split.sum() == 83
    print("Completed at periods of 5, 10 and 30 updates:", [0, 0, 83])

    check = experiment("controls/data/coupled.csv").query(
        'signal == "closed" and amplitude == 0.63 and strict == 1').set_index("seed")
    assert set(check.index) == set(seeds)
    final = result[result.completed == 1][["history", "seed"]].copy()
    with np.load(blob(GRAY_FILES + "trajectories.npz")) as data:
        names = final.history + "_" + final.seed.astype(str)
        temp = np.stack([data[name + "_T"] for name in names])
        light = np.stack([data[name + "_L"] for name in names])
    assert light.shape == temp.shape == (108, 18 * 30)
    ref = OPTIMUM * (light / 1.26) ** 0.25
    gradual = (final.history == "gradual").to_numpy()
    for arm, t, col in [("living", temp, "rms"), ("fixed", ref, "fixed_rms")]:
        rms = np.sqrt(np.mean((t - OPTIMUM) ** 2, axis=1))
        inside = np.sum(abs(t - OPTIMUM) <= BAND, axis=1)
        np.testing.assert_allclose(rms[gradual], check.loc[final.seed[gradual], col], rtol=0, atol=1e-10)
        final[arm + "_rms_K"] = rms
        final[arm + "_in_band_of_540"] = pd.array(inside, dtype="Int64")
        for history, ids in [("gradual", gradual), ("late", ~gradual)]:
            print(history, arm, "mean RMS", round(rms[ids].mean(), 4),
                  "in band", inside[ids].sum(), "/", t[ids].size)
    assert (final.living_rms_K < final.fixed_rms_K).all()
    assert (final.living_in_band_of_540 > final.fixed_in_band_of_540).all()
    return result.merge(final, how="left", validate="1:1"), seeds


def on_copies(seeds):
    # The unprepared population and the copy after adjustment at mean light
    # have different peak counts at cycle 26.
    prior = experiment("fast_cycles/data/learning.csv")[["time", "seed", "split"]]
    copies = experiment("fast_cycles/data/intact.csv").query('condition == "training"')
    tests = prior.merge(copies, on=["time", "seed"], suffixes=("_prior", "_copy"), validate="1:1")
    assert len(tests) == 83 * 47 and tests.error2.isna().sum() == 4
    for cycle, split, passes, later in [(17, 83, 0, 79), (26, 80, 83, 83), (46, 83, 83, 83)]:
        a = tests[tests.time == 30 * cycle]
        assert set(a.seed) == set(seeds) and (a.settling == 10).all()
        assert a.split_prior.sum() == split and a.split_copy.sum() == 83
        assert (2 * a.error2 <= a.error0).sum() == passes
        assert (2 * a.error9 <= a.error0).sum() == later
        print("cycle", cycle, "prior peaks", split, "halved at 2 and 9", passes, later,
              "median error at 2", round(a.error2.median(), 3))

    # First collapse 24 random assignments within each population.
    steps = experiment("local_cooling/data/steps.csv")
    n = steps.groupby(["seed", "pairing"]).size().unstack()
    assert set(n.index) == set(seeds)
    assert ((n.original == 1) & (n.random == 24) & (n.reversed == 1)).all()
    cols = ["initial", "after_one", "after_two"]
    per = steps.groupby(["seed", "pairing"])[cols].median()
    observed = per.groupby("pairing").median().round(1)
    assert observed.loc[["original", "random", "reversed"]].values.tolist() == [
        [9.1, 2., 1.3], [9.1, 9.1, 9.1], [9.1, 14.6, 20.3]]
    print(observed)

    track = experiment("controls/data/consequence.csv")
    selected = track[track.signal.isin(["closed", "held", "return", "local"])]
    assert selected[selected.step <= 1].groupby(["seed", "sign", "step"]).fingerprint.nunique().eq(1).all()
    assert selected.groupby(["signal", "seed", "step"]).sign.nunique().eq(2).all()
    err = np.sqrt(((selected["T"] - OPTIMUM) ** 2).groupby(
        [selected.signal, selected.seed, selected.step]).mean())
    med = err.groupby(["signal", "step"]).median().unstack()
    assert med.loc[["closed", "held", "return"], 10].round(1).tolist() == [1.9, 43.8, 1.9]
    print(med[[0, 1, 2, 9, 10]].round(3))
    # Confirm that acquisition, alignment, feedback, and withdrawal
    # refer to the same intact responses, one population at a time.
    intact = copies.query("time == 1380").set_index("seed").loc[seeds]
    on = err.xs("closed", level="signal").unstack().loc[seeds]
    np.testing.assert_allclose(
        on, intact[[f"error{i}" for i in range(11)]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(on[[0, 1, 2]], per.xs("original", level="pairing").loc[seeds],
                               rtol=0, atol=1e-12)
    off = err.xs("held", level="signal").unstack().loc[seeds]
    assert (off[2] > on[2]).all()
    for signal, expected in {"closed": (83, 83), "held": (9, 0),
                             "local": (44, 0), "return": (9, 83)}.items():
        panel = err.xs(signal, level="signal").unstack().loc[seeds]
        assert panel.shape == (83, 11) and panel.notna().all().all()
        assert tuple((2 * panel[j] <= panel[0]).sum() for j in (2, 9)) == expected
    assert med.loc["local", [0, 1, 2, 9]].round(1).tolist() == [9.1, 2., 4.5, 36.8]
    for channel, expected in [("closed", [166, 166]), ("held", [166, 0])]:
        z = selected.query("signal == @channel and step in [2, 9]")
        assert (z.groupby("step").size() == 166).all()
        assert ((abs(z["T"] - OPTIMUM) <= BAND).groupby(z.step).sum().tolist() == expected)
        assert ((z.A > GRAY) == (z.sign == 1)).all()
    w = experiment("fast_cycles/data/withdrawal.csv.gz")
    assert not w.duplicated(["seed", "age"]).any()
    assert w.settled.eq(10).all() and w.complete.eq(2).all()
    start = w[w.age == 0].set_index("seed").loc[seeds]
    np.testing.assert_allclose(on[[0, 2]], start[["initial", "after"]], rtol=0, atol=1e-12)
    for age, peaks, rapid in [(0, 83, 83), (36, 83, 22), (60, 83, 0), (144, 0, 0)]:
        row = w[w.age == age].set_index("seed")
        assert set(row.index) == set(seeds)
        assert row.split.sum() == peaks and row.passed.sum() == rapid
        print("withdrawal", age, "lifetimes, split", peaks, "rapid", rapid,
              "median", round(row.after.median(), 3))

    # Independent transfer experiment, with randomized 8–16% steps.
    matched = experiment("paired/data/trials.csv.gz").query("matched == 1").copy()
    assert set(matched.seed) == set(seeds) and matched.completed.eq(10).all()
    np.testing.assert_allclose(matched["mean"], GRAY, rtol=0, atol=1e-12)
    matched["probe_type"] = np.where(matched.change == 0, "steady", "changed")
    assert matched.groupby(["seed", "history", "probe"]).size().eq(16).all()
    errors = (matched.tenth - OPTIMUM) ** 2
    pairs = np.sqrt(errors.groupby([matched.seed, matched.probe_type, matched.history]).mean()).unstack()
    for test, values in [("changed", [1.8, 7.8]), ("steady", [1.7, 0.2])]:
        a = pairs.xs(test, level="probe_type")
        assert a[["gradual","weather"]].median().round(1).tolist() == values
        assert (a.gradual < a.weather).all() if test == "changed" else (a.gradual > a.weather).all()
        print(test, "cycles and control", values, "K")

    pair = experiment("temperature/data/histories.csv").query(
        'series == "sine" and signal in ["thermal", "separate"]')
    assert len(pair) == 200 and pair.strict.eq(1).all() and pair.amplitude.eq(.36).all()
    assert pair.groupby("seed").draws_sha256.nunique().eq(1).all()
    rms = pair.pivot(index="seed", columns="signal", values="rms")
    sd = experiment("temperature/data/sensitivity.csv").pivot(
        index="seed", columns="signal", values="median_sd")
    assert len(sd) == 100 and sd.index.equals(rms.index)
    assert (rms.thermal < rms.separate).all() and (sd.thermal < sd.separate).all()
    print("Fixed offsets", rms.median().round(2).to_dict(), "gray",
          round(pair.groupby("seed").fixed_rms.first().median(), 2))


def regions():
    # The 200 western tests include starts with pauses. Use one row per
    # paired history even though both signs and several pathways were tested.
    x = experiment("competition/data/trials.csv.gz")
    z = x[x.stage == "cycle46"].copy()
    assert len(z) == 400 and z.groupby("seed").sign.nunique().eq(2).all()
    result = z.groupby("seed")[["missed_prior", "missed_prep"]].max()
    result["batch"] = np.where(result.index < 407, "first", "repeat")
    assert result.groupby("batch").size().tolist() == [100, 100]
    assert (result.missed_prep == 0).all()
    for arm, k in [("live", 198), ("masked", 0)]:
        passed = abs(z["T_" + arm] - OPTIMUM).groupby(z.seed).max() <= BAND
        assert passed.sum() == k
        result[arm + "_pass_both"] = passed.astype(int)
    assert (z.groupby("seed").E_masked.nunique() == 1).all()
    result["uninterrupted"] = result.missed_prior.eq(0).astype(int)
    assert result.groupby("batch").uninterrupted.sum().tolist() == [70,62]
    print(result.groupby(["batch", "uninterrupted"]).live_pass_both.agg(["size", "sum"]))
    same_age = x[x.stage == "steady"]
    assert same_age.seed.nunique() == 200 and (
        abs(same_age.T_live - OPTIMUM).groupby(same_age.seed).max() <= BAND).sum() == 0

    # "steady" means a separate equal-age population under steady light
    # from founding. "later" follows 36 steady lifetimes after the cycles.
    assert same_age[["missed_prior","missed_prep","pause_west","pause_live"]].eq(0).all().all()
    assert ((same_age.E_live - same_age.E_start) * same_age.sign < 0).all()
    later = x[x.stage == "later"]
    assert later.seed.nunique() == 200 and later.groupby("seed").pause_live.sum().ge(1).all()
    assert (z.groupby("seed").missed_prior.nunique() == 1).all()
    first = result.query('batch == "first" and uninterrupted == 1').index
    control = experiment("regions/data/responses.csv").query(
        'date == "cycles" and climate == "shared" and seed < 407')
    west = control[control.seed.isin(first)].copy()
    assert west.wait10.eq(0).all()
    for arm, expected in [("both", [70, 70]), ("masked", [0, 70]), ("west", [0, 70]), ("east", [0, 0])]:
        rows = west[west.rule == arm].set_index(["seed", "sign"])
        assert len(rows) == 140 and rows.index.is_unique and rows.wait2.eq(0).all()
        assert [(abs(rows[t] - OPTIMUM).groupby(level="seed").max() <= BAND).sum()
                for t in ["temp1", "temp2"]] == expected
        if arm in ("both", "masked"):
            outcome = "T_live" if arm == "both" else "T_masked"
            z1 = z.set_index(["seed", "sign"]).loc[rows.index]
            np.testing.assert_allclose(rows.temp1, z1[outcome], rtol=0, atol=1e-12)
        for t in (1, 2):
            new = np.sqrt(((rows[f"temp{t}"] - OPTIMUM)**2).groupby(level="seed").mean())
            label = "west_only" if arm == "west" else arm
            if arm != "east":
                result[f"western_disturbance_{label}_rms_{t}_K"] = new
            print("western disturbance", arm, t, "updates", round(new.median(), 3))
    assert (result.loc[first, "western_disturbance_both_rms_2_K"] < result.loc[first, "western_disturbance_masked_rms_2_K"]).all()
    # Check all first-batch starts as a separate analysis, retaining pauses.
    place = experiment("regions/data/placement.csv").query('climate == "shared" and seed < 407')
    assert place.groupby(["date", "moved"]).rapid.agg(["sum", "count"]).values.tolist() == [
        [100, 100], [0, 100], [100, 100]]
    assert place.light_wait.eq(0).all()
    org = experiment("regions/organization.csv")
    assert set(org.seed) == set(first)
    chi = org.pivot(index="seed", columns="stage", values="chi")
    assert (chi.mixed > chi.steady).all()
    assert round((chi.mixed/chi.steady).median(), 2) == 4.62
    for stage, count in [("cycles",70), ("steady",0), ("mixed",70)]:
        rows = org[org.stage == stage].set_index("seed")
        assert len(rows) == 70 and rows.rapid.sum() == count
        print(stage, count, "passes, median RMS", round(rows.two.median(), 2))
        key, move = ("steady", 1) if stage == "mixed" else (stage, 0)
        all_rows = place[(place.date == key) & (place.moved == move)].set_index("seed")
        np.testing.assert_allclose(rows.two, all_rows.loc[rows.index, "two"], atol=1e-12, rtol=0)
        result[stage + "_step_rms_K"] = rows.two
    base = experiment("regions/data/placement.csv").query(
        'date == "cycles" and climate == "shared" and moved == 0').set_index("seed")
    return common_regional_histories(result, z, base)


def common_regional_histories(result, western, placement):
    """Align the two batches of regional starts, including interrupted exposure."""
    episodes = experiment("regions/data/episodes.csv").query(
        'date == "cycles" and climate == "shared" and batch in ["first", "repeat"]'
    ).set_index("seed").sort_index()
    assert episodes.index.is_unique and episodes.index.equals(result.index)
    assert episodes.batch.equals(result.batch)
    np.testing.assert_array_equal(episodes.exposure_wait, result.missed_prior)
    np.testing.assert_array_equal(episodes.prep_wait, result.missed_prep)
    assert not western[["pause_west", "pause_live", "pause_masked"]].any().any()
    for arm, name in (("start", "onset"), ("live", "both_rms_1"), ("masked", "masked_rms_1")):
        errors = (western["T_" + arm] - OPTIMUM) ** 2
        scores = np.sqrt(errors.groupby(western.seed).mean())
        key = f"western_disturbance_{name}_K"
        if key in result:
            prior = result[key].dropna()
            np.testing.assert_allclose(scores.loc[prior.index], prior, rtol=0, atol=1e-12)
        result[key] = scores

    ids = result.query("uninterrupted == 1").index
    assert len(ids) == 132
    same = result.loc[ids]
    assert same.live_pass_both.sum() == 131 and same.masked_pass_both.sum() == 0
    assert (same.western_disturbance_both_rms_1_K < same.western_disturbance_masked_rms_1_K).all()
    assert same.groupby("batch").live_pass_both.sum().to_dict() == {"first":70, "repeat":61}
    print("West after 1 update, uninterrupted histories", len(ids),
          same[["western_disturbance_onset_K", "western_disturbance_both_rms_1_K", "western_disturbance_masked_rms_1_K"]].median().round(3).to_dict())

    # The same regional exposures enter two distinct tests. Independently
    # reconstruct the eastern mean from the global temperature and the
    # west-minus-east mean albedo, before any western intervention.
    reg = experiment("competition/data/regions.csv").query(
        'reference == "regional" and time in (0, 360)')
    intact = reg.query('rule == "mutation"')
    assert not intact[["waits", "prep", "light_wait"]].any().any()
    stages = experiment("competition/data/trials.csv.gz")
    for time, stage, key in [(0, "cycle46", "cycles"), (360, "later", "steady")]:
        values = intact[intact.time == time].set_index("seed").sort_index()
        assert values.index.is_unique and values.index.equals(ids)
        mean = 1 - 5.67e-8 * values.temperature**4 / (917 * 1.26)
        east = mean - (5 / 8) * values.gap
        signals = stages[stages.stage == stage]
        observed = signals.pivot(index="seed", columns="sign", values="E_start").loc[ids]
        for sign in (-1, 1):
            np.testing.assert_allclose(observed[sign], east, rtol=0, atol=1e-12)
        assert values.rapid.eq(int(time == 0)).all()
        assert (2 * values.two <= values.initial).eq(values.rapid).all()
        # The original first batch has additional controls. Keep the
        # first-batch values as an independent check of the combined rows.
        for name, col in [(key, "two")] + ([("mixed", "mixed_two")] if time else []):
            prior = result[name + "_step_rms_K"].dropna()
            np.testing.assert_allclose(prior, values.loc[prior.index, col], rtol=0, atol=1e-12)
            result[name + "_step_rms_K"] = values[col]
            print("Two-update step", name, "median", round(values[col].median(), 3),
                  "by batch", values.groupby("batch")[col].median().round(3).to_dict())
        if not time:
            np.testing.assert_allclose(placement.loc[ids, "two"], values.two, rtol=0, atol=1e-12)
        else:
            assert values.mixed_rapid.eq(1).all()
            assert (2 * values.mixed_two <= values.initial).all()
            assert (values.mixed_two < values.two).all()
            print("Median reduction in paired error (K)", round((values.two - values.mixed_two).median(), 3))

    # Reducing each population to two fixed shades is a separate intervention.
    before = reg.query('rule == "pair" and time == 0').set_index("seed").sort_index()
    fixed = reg.query('rule == "pair" and time == 360').set_index("seed").sort_index()
    assert before.index.equals(ids) and fixed.index.equals(ids)
    assert before.rapid.eq(1).all() and fixed.rapid.sum() == 60 and fixed.mixed_rapid.eq(1).all()
    lost = fixed[fixed.rapid == 0]
    assert len(lost) == 72 and (lost.within < 1e-25).all() and (lost.light > lost.dark).all()
    np.testing.assert_allclose(lost.gap, lost.light - lost.dark, rtol=0, atol=1e-12)
    for col in ["rapid", "mixed_rapid"]:
        result["fixed_pair_" + col] = fixed[col].astype(int).reindex(result.index).astype("Int64")
    return result.reset_index()


def step_and_transfer(starts, seeds):
    """Report the same two deadlines, keeping each preparation separate."""
    teaching = experiment("fast_cycles/data/intact.csv").query('condition == "training"')
    selected = teaching[teaching.time.isin([510, 780, 1380])]
    errors = selected.pivot(index="seed", columns="time",
                            values=["error0", "error1", "error2", "error9"])
    assert errors.index.equals(seeds) and errors.notna().all().all()
    assert (2 * errors.error2 <= errors.error0).sum().tolist() == [0, 83, 83]
    assert (2 * errors.error9 <= errors.error0).sum().tolist() == [79, 83, 83]
    assert (errors.error2[1380] < errors.error2[780]).sum() == 83
    assert (errors.error9[1380] > errors.error9[780]).sum() == 78
    print("Opposite 12% steps at three dates, median RMS error in K")
    print(errors.median().unstack(0).round(3))

    # Figure 5A,B used three updates with mutation and matched mean albedo.
    # Only the exposed side has an archived third reading in matched.csv.gz.
    matched = experiment("learning/data/matched.csv.gz").query('lifetime == 138')
    matched = matched.set_index("seed").loc[seeds]
    assert matched.prep.eq(3).all()
    np.testing.assert_allclose(matched.test_mean, GRAY, rtol=0, atol=1e-12)
    z = experiment("paired/data/trials.csv.gz").query('matched == 1 and history == "gradual"')
    for test, changed in (("step", 1), ("steady", 0)):
        rows = z[z.change.ne(0) == changed]
        tenth = np.sqrt(((rows.tenth - OPTIMUM) ** 2).groupby(rows.seed).mean())
        np.testing.assert_allclose(matched[test + "9"], tenth.loc[seeds], rtol=0, atol=1e-12)

    # Figure 5C,D used ten updates with mutation off and no albedo adjustment.
    # Restrict its time course to the 78 histories completing replay.
    series = experiment("learning/data/course.csv.gz")
    assert not series.duplicated(["seed", "arm", "lifetime"]).any()
    ages = series[series.lifetime == 138]
    for arm in ("control", "cycles"):
        assert set(ages.loc[ages.arm == arm, "seed"]) == set(seeds)
    assert ages.prep.eq(10).all()
    for col in ("step2", "step9"):
        x = ages.pivot(index="seed", columns="arm", values=col)
        assert (x.cycles < x.control).all()
    print("Unmatched transfer at 138 lifetimes")
    print(ages.groupby("arm")[["step0","step1","step2","step9","steady2","steady9"]].median().round(3))
    replay = starts.query('history == "gradual" and replay_completed == 1', engine="python")
    history = series[series.seed.isin(replay.seed) & (series.arm == "cycles")]
    assert len(history) == 78 * 63
    assert history.loc[history.prep != 10, "lifetime"].tolist() == [108]
    for col in ("step2", "step9"):
        x = history.pivot(index="seed", columns="lifetime", values=col)
        assert (x[138] < x[0]).all() and (x[498] > x[138]).all() and (x[636] < x[498]).all()
    print("Unmatched transfer among 78 completers, K")
    print(history[history.lifetime.isin([0, 138, 498, 636])].groupby(
        "lifetime")[["step0","step1","step2","step9"]].median().round(3))


def period_comparison():
    extended = experiment("controls/data/long.csv")
    assert len(extended) == 240 and (extended.stopped == extended.updates).all()
    assert not extended.duplicated(["seed", "period"]).any()
    assert (extended.rapid <= extended.measured).all()
    with np.load(blob("src/daisyworld/data/phase/seasonal_map.npz")) as survey:
        assert survey["split"].shape == (3, 15, 22)
        count = survey["split"].astype(int)
        failed = survey["failed"].astype(int)
        assert np.all((count >= 0) & (failed >= 0) & (failed + count <= 40))
        assert failed.sum() == 13175 and count.sum() == 7643
        print("Period survey of 39,600 starts, interrupted, split, remaining",
              failed.sum(), count.sum(), (40 - failed - count).sum())
        mut, = np.flatnonzero(survey["mut"] == .008)
        amp, = np.flatnonzero(survey["amps"] == .625)
        for period, success, interruption in [(14,0,40), (35,40,0), (375,0,0)]:
            p, = np.flatnonzero(survey["periods"] == period)
            assert (count[mut,amp,p], failed[mut,amp,p]) == (success, interruption)
        for period, original, split, rapid in [(35, 40, 39, 40), (115, 31, 31, 0)]:
            p, = np.flatnonzero(survey["periods"] == period)
            assert survey["split"][mut, amp, p] == original
            trial = extended[extended.period == period]
            assert trial.original_split.sum() == original
            assert len(trial) == trial.measured.sum() == 40
            assert trial.extended_split.sum() == split
            assert trial.rapid.sum() == rapid
            assert (trial.rapid == (2*trial.two <= trial.initial)).all()
            print("period", period, "updates, map", original, "extended", split,
                  "tested 40, rapid", rapid, "median", round(trial.two.median(), 3))
    # An interrupted bright branch leaves no paired response score.
    remaining = extended[extended.period >= 300]
    assert remaining.extended_split.sum() == 0
    assert remaining.groupby("period").measured.sum().tolist() == [13, 4, 0, 1]


def steady_controls():
    # Table S20 compares late errors over a fixed window. Its rows E and F
    # were also run longer, so "late" does not mean equilibrium.
    times = experiment("disconnection/data/windows.csv")
    last = times[times.end == 4400]
    assert last.start.eq(3400).all()
    batches = last.pivot(index=["arm", "seed"], columns="light", values="rms")
    assert batches.notna().all().all()
    batches["step"] = np.sqrt((batches.down**2 + batches.up**2)/2)
    batches.rename(columns={"constant": "steady"}, inplace=True)
    stats = batches.groupby(level="arm").median()
    report = experiment("disconnection/data/table.csv").set_index("arm")
    paired = experiment("disconnection/data/paired.csv")
    times_to_half = paired.groupby("arm").half_updates.median() / 10
    np.testing.assert_allclose(times_to_half, report.loc[times_to_half.index, "half_lifetimes"],
                               atol=1e-10, rtol=0)
    cols = ["steady", "step", "slow", "fast"]
    np.testing.assert_allclose(stats[cols], report.loc[stats.index, cols], rtol=1e-10, atol=1e-10)
    assert report.drop(index="fixed").n.eq(16).all()
    assert (last[last.arm != "gray"].total_paused == 0).all()
    assert last.total_paused.gt(0).sum() == 32
    assert (batches.xs("model").fast < batches.xs("own").fast).all()
    assert (batches.xs("model").slow > batches.xs("own").slow).all()
    assert (last[last.arm != "gray"].n_paused == 0).all()
    for period, share in [("slow", .476), ("fast", .50)]:
        pauses = last[(last.arm == "gray") & (last.light == period)].n_paused
        np.testing.assert_allclose(pauses.sum()/(16*1000*10), share)
    census = experiment("disconnection/data/last.csv")
    assert census.filter(regex=r"^b[0-9]").sum(axis=1).eq(8000).all()
    neutral = times[(times.end == 44400) & (times.light == "constant")]
    assert neutral.groupby("arm").rms.median().round(1).to_dict() == {"lottery": 26.4, "site": 22.4}
    print("Late errors in Table S20, K", stats[cols].round(1), sep="\n")



def binary_test():
    with np.load(blob(GRAY_FILES + "binary.npz")) as data:
        keys = [k[:-5] for k in data if k.endswith("_bits")]
        assert len(keys) == 108
        levels = np.stack([data[k+"_bits"] for k in keys])
        albedo = np.stack([data[k+"_A"][:,9] for k in keys])
        temp = np.stack([data[k+"_T"][:,9] for k in keys])
        assert levels.shape == (108,256) and len(np.unique(levels,axis=0)) == 84
        assert np.array_equal(albedo > GRAY, levels) and (abs(temp-OPTIMUM) <= BAND).all()
    with np.load(blob("experiments/competition/data/endpoints.npz")) as replay:
        repeated = np.stack([replay[k][1] for k in keys])
        assert np.array_equal(repeated[:,:,1] > GRAY, repeated[:,:,0])
        assert (abs(repeated[:,:,2]-OPTIMUM) > BAND).sum() == 1
    probes = experiment("competition/data/probes.csv")
    for t, hits in [("two",[108,32,0]), ("nine",[108,108,106])]:
        counts = (2 * probes[t] <= probes.onset).groupby(probes.interval).sum()
        assert counts.index.tolist() == [1,64,256] and counts.tolist() == hits
        print(t, "updates, probes after intervals 1, 64, 256", hits)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that verification is enabled.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=PROJECT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    starts, seeds = main_exposure()
    on_copies(seeds)
    step_and_transfer(starts, seeds)
    separate = regions()
    period_comparison()
    steady_controls()
    binary_test()
    output(starts, "exposure_starts.csv")
    output(separate, "regional_starts.csv")
