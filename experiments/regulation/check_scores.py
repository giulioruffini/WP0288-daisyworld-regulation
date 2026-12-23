"""Verify the temperatures and counts in the shared WP0288 step comparison.

This reads saved records. It never simulates reproduction or replaces a table.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

import cohorts as archive

HERE = Path(__file__).resolve().parent
TEMPERATURE = 295.5
TIMES = [0, 1, 2, 9]


def errors(frame, keys, n):
    """Keep both signs. A missing temperature at a date means no score there."""
    assert frame.groupby(keys).size().eq(n).all()
    cols = [f"T{t}" for t in TIMES]
    groups = frame.groupby(keys)
    assert groups[cols].count().isin([0, n]).all().all()
    squared = (frame[cols] - TEMPERATURE) ** 2
    rms = np.sqrt(squared.groupby([frame[k] for k in keys]).mean())
    return rms.set_axis(TIMES, axis=1)


def report(label, table, expected, counts=None):
    observed = table.median().round(1).to_numpy()
    np.testing.assert_allclose(observed, expected, equal_nan=True, atol=1e-10)
    printed = [label, *("—" if np.isnan(v) else f"{v:.1f}" for v in observed)]
    if counts is not None:
        for t, wanted in zip((2, 9), counts):
            ok = table[t].notna()
            if wanted is None:
                assert not ok.any()
                printed.append("—")
                continue
            assert ok.all()
            passed = int((2 * table[t] <= table[0]).sum())
            assert passed == wanted, (label, t, passed)
            printed.append(f"{passed}/{len(table)}")
    print("  ".join(printed))


def check_speed():
    """Table 3 times first crossings in each direction with mutation active."""
    data = "plateaus/data/"
    audit = archive.experiment(data + "audit.csv")
    shared = audit.loc[audit.arm == "coupled"]
    trained = archive.experiment(data + "trained.csv")
    print("Table 3. Median time to halve absolute error in lifetimes (dimmer, brighter)")
    for label, rows, expected in [
        ("Founders", shared.loc[shared.start == "direct"], [27.5, 27.6]),
        ("Steady", shared.loc[shared.start == "grown"], [5.1, 4.3]),
        ("Cycles", trained, [0.1, 0.1]),
    ]:
        times = rows.pivot(index="seed", columns="sign", values="first_half")
        times = times[["dimmer", "brighter"]]
        assert times.shape == (16, 2) and times.ge(1).all().all()
        assert (rows.first_half.eq(1) == (2*rows.e1.abs() <= rows.initial.abs())).all()
        if label == "Cycles":
            assert times.eq(1).all().all()
        medians = times.median() / 10
        np.testing.assert_allclose(medians, expected, rtol=0, atol=1e-12)
        print(label, *medians)


def check_turnover(data):
    """Match marked adults and subsequent temperature scores to the exposure series."""
    frame = pd.read_csv(data / "turnover.csv")
    exposure = pd.read_csv(data.parent / "exposure_starts.csv")
    keys = ["history", "seed"]
    joined = frame.merge(exposure[exposure.completed.eq(1)], on=keys, how="outer",
                         validate="1:1", indicator=True, suffixes=("", "_archive"))
    assert joined._merge.eq("both").all() and len(joined) == 108
    for field in ("living_rms_K", "fixed_rms_K"):
        np.testing.assert_allclose(joined[field], joined[field + "_archive"], rtol=0., atol=5.1e-9)
    assert frame[["bright_increases", "dim_decreases"]].eq(18).all().all()
    assert frame.living_last9_K.lt(frame.fixed_last9_K).all()
    for arm, expected in (("gradual", (83, 72, 91, 142)), ("late", (25, 76, 94, 117))):
        last = frame.loc[frame.history.eq(arm), "last_replacement"]
        assert (len(last), last.min(), last.median(), last.max()) == expected
    assert frame.last_replacement.max() < 5 * 30
    print("S1.3. Verified 108 matched histories, complete turnover and correction over the final nine cycles.")


def check_evolution(data):
    """Distinguish the rule during evolution from the rule during a new test."""
    x = archive.experiment("plateaus/data/recording.csv")
    assert len(x) == 1600 and not x.duplicated(["seed","trained","match","used"]).any()
    assert x.groupby("seed").trained.nunique().eq(4).all()
    for match in ("mean", "light"):
        t = x[(x.match == match) & (x.used == "shared")]
        assert len(t) == 400
        actual = t[t.trained == "shared"].set_index("seed")
        replay = t[t.trained == "replay"].set_index("seed")
        assert set(actual.index) == set(replay.source)
        assert not (replay.source == replay.index).any()
        assert replay.source.map(actual.record_hash).eq(replay.source_hash).all()
        for j in (0, 2, 9):
            rms = np.hypot(t[f"dim{j}"] - TEMPERATURE, t[f"bright{j}"] - TEMPERATURE) / np.sqrt(2)
            np.testing.assert_allclose(rms, t[f"rms{j}"], atol=1e-10)
        np.testing.assert_allclose(t.rms0, 8.902181, atol=1e-6)
        success = (2 * t.rms2 <= t.rms0).groupby(t.trained).sum()
        assert success.to_dict() == {"shared":100, "replay":100, "own":0, "one_parent":0}
        assert t.groupby("trained").size().eq(100).all()
        if match == "mean":
            medians = t.groupby("trained")[["rms1","rms2","rms9"]].median()
            order = ["shared", "one_parent", "own", "replay"]
            np.testing.assert_array_equal(medians.loc[order].round(2).values,
                [[5.41,3.67,.60], [8.63,8.36,6.83], [8.59,8.29,6.62], [5.40,3.65,.59]])
        print("S7.2, matching", match, "halved at 2", success.to_dict())

    p = archive.experiment("temperature/data/histories.csv")
    p = p.query('series=="sine" and signal in ["thermal","separate"]')
    assert len(p) == 200 and p.seed.nunique() == 100
    assert (p.strict == 1).all() and (p.split_checks > 0).all()
    assert p.groupby("seed")[["light_sha256","draws_sha256"]].nunique().eq(1).all().all()
    assert p.fixed_rms.round(1).eq(15.2).all()
    assert (p.rms < p.fixed_rms).eq(p.signal == "thermal").all()
    assert (p.rms > p.fixed_rms).eq(p.signal == "separate").all()
    assert p.groupby("signal").rms.median().round(1).to_dict() == {"thermal":11.5,"separate":28.4}
    subset = archive.experiment("temperature/data/sensitivity.csv")
    sd = subset.pivot(index="seed", columns="signal", values="median_sd")
    assert sd.shape == (100, 2) and (sd.separate > sd.thermal).all()
    assert sd.median().round(2).to_dict() == {"thermal":.17,"separate":.31}
    print("Figure S1. Both groups appeared in every population. Greater dispersion without feedback in all pairs.")

    raw = pd.read_csv(data / "feedback_history.csv")
    assert not raw.duplicated(["seed","signal","test"]).any() and len(raw)==600
    merged = raw.merge(p, on=["seed","signal"], how="left", validate="m:1")
    assert (merged.evolved_hash == merged.sha256).all()
    assert raw.groupby(["signal","test"]).size().eq(100).all()
    done = raw.ready.eq(1)
    assert done.eq(~((raw.test == "common") & (raw.signal == "separate"))).all()
    failed = raw[~done]
    assert len(failed) == 100 and failed.prep.eq(0).all()
    assert [round(failed.base_T.min(),1), round(failed.base_T.max(),1)] == [340.5, 348.2]
    assert (failed.base_T - 20 > TEMPERATURE + 1/np.sqrt(.003265)).all()
    assert raw.loc[done & raw.test.eq("common"), "prep"].eq(10).all()
    assert raw.loc[raw.test == "light", "evolved_hash"].equals(raw.loc[raw.test == "light", "initial_hash"])
    np.testing.assert_allclose(raw.loc[raw.test != "common", "base_T"], TEMPERATURE, atol=1e-9)
    for j in range(10):
        rms = np.hypot(raw[f"dim{j}"] - TEMPERATURE, raw[f"bright{j}"] - TEMPERATURE) / np.sqrt(2)
        assert rms.notna().equals(done)
        np.testing.assert_allclose(raw[f"E{j}"], rms, rtol=0., atol=6.e-10, equal_nan=True)
    for test, rule, expected, n in [
        ("common", "thermal", [9.9,8.2,7.1,3.3], 100),
        ("light", "thermal", [8.9,8.1,7.3,4.2], 78),
        ("light", "separate", [8.9,7.1,5.8,2.8], 100),
        ("mean", "thermal", [8.9,8.2,7.6,4.8], 19),
        ("mean", "separate", [8.9,7.6,6.7,3.1], 100),
    ]:
        d = raw[(raw.test == test) & (raw.signal == rule)].set_index("seed")
        report(f"S1.4 {test} {rule}", d[[f"E{j}" for j in TIMES]].set_axis(TIMES,axis=1),
               expected, [0,n])
    for test in ("mean", "light"):
        err = raw[raw.test == test].pivot(index="seed", columns="signal", values="E9")
        assert len(err)==100 and (err.separate < err.thermal).all()
    phase = pd.read_csv(data / "feedback_phases.csv").set_index(["signal","seed"])
    assert phase.shape == (200, 30) and phase.index.is_unique and phase.isin([0,1]).all().all()
    assert set(phase.index)==set(p.set_index(["signal","seed"]).index)
    assert phase.loc["thermal"].values.sum()==3000
    assert phase.loc["separate"].values.sum()==1570
    print("S1.4. Verified the phase check, every failed preparation and all paired outcomes.")


def check_communication(data):
    """Table S2 and the unadjusted phase and step tests in S1.4."""
    h = archive.experiment("temperature/data/histories.csv")
    h = h[h.series.eq("sine") & h.signal.isin(["closed","thermal","separate"])]
    assert len(h) == 300 and h.strict.eq(1).all() and (h.split_checks > 0).all()
    assert h.groupby("seed")[["light_sha256","draws_sha256"]].nunique().eq(1).all().all()
    assert h.groupby("signal").rms.median().round(1).to_dict() == {
        "closed":11.6, "thermal":11.5, "separate":28.4}
    L = 1.26 + .36*np.sin(2*np.pi*np.arange(30)/30)
    gray = np.mean(((917*L*(1-archive.GRAY)/5.67e-8)**.25 - TEMPERATURE)**2)**.5
    np.testing.assert_allclose(h.fixed_rms, gray, atol=1e-10, rtol=0)
    assert (h.rms > gray).eq(h.signal.eq("separate")).all()
    frame = pd.read_csv(data/"feedback_cycles.csv.gz")
    steps = pd.read_csv(data/"feedback_steps.csv.gz")
    index = ["seed","phase","evolution"]
    assert len(frame) == 21000 and len(steps) == 6000
    assert not frame.duplicated(index+["test"]).any() and not steps.duplicated(index).any()
    assert frame.groupby(index)[["start","mean","sd"]].nunique().eq(1).all().all()
    assert frame.phase.between(1,30).all()
    end = frame[frame.phase.eq(30)].merge(h, left_on=["seed","evolution"],
        right_on=["seed","signal"], how="left", validate="m:1")
    assert end.start.eq(end.sha256).all()
    assert steps.set_index(index).start.sort_index().equals(
        frame[frame.test.eq("closed")].set_index(index).start.sort_index())

    def pooled(x):
        return (x.pow(2).groupby(level="seed").mean())**.5

    results = {}
    for pair, (one,two,complete,better) in {
        ("closed","closed"):(11.3,11.3,3000,3000), ("separate","closed"):(25.4,6.2,1588,1673),
        ("closed","separate"):(24.0,25.7,3000,0), ("separate","separate"):(32.3,32.6,3000,0),
        ("thermal","thermal"):(11.2,11.2,3000,3000), ("separate","thermal"):(27.2,5.5,1399,1489),
        ("thermal","separate"):(23.8,25.5,3000,0)
    }.items():
        d = frame[(frame.evolution == pair[0]) & (frame.test == pair[1])]
        d = d.set_index(["seed","phase"]).sort_index()
        assert len(d) == 3000 and d.groupby(level="seed").size().eq(30).all()
        scores = pooled(d[["rms1","rms2"]])
        assert scores.median().round(1).tolist() == [one,two]
        assert d.miss1.eq(0).sum() == complete and d.miss2.eq(0).all()
        assert d.rms1.lt(gray).sum() == better
        assert scores.rms1.lt(gray).eq(pair[0]==pair[1]!="separate").all()
        assert d.rms2.lt(gray).eq(pair[1]!="separate").all()
        print("Communication", pair, "median RMS", one,two, "uninterrupted", complete,
              "below gray in first cycle", better)
        results[pair] = d

    for on in ("closed","thermal"):
        live, restored = results[on,on], results["separate",on]
        assert (pooled(restored.rms1) > pooled(live.rms1)).all()
        assert (restored.rms2 < live.rms2).all()
    live, restored = results["closed","closed"], results["separate","closed"]
    assert (restored.sd > live.sd).all()
    assert [round(f.sd.groupby(level="seed").median().median(), 2)
            for f in (live,restored)] == [.20,.38]
    assert (restored.miss1 & (restored.miss1+1)).eq(0).all()
    waits = restored.miss1.map(int.bit_count)
    assert [waits[waits.gt(0)].min(), waits.max()] == [2,22]
    no_pause = waits.eq(0)
    counts = no_pause.groupby(level="seed").sum()
    assert [counts.min(),counts.max()] == [14,17]
    assert (no_pause & restored.rms1.lt(gray)).sum() == 1588
    assert (no_pause & restored.rms1.lt(live.rms1)).sum() == 1580
    assert (pooled(restored.rms1[no_pause]) < pooled(live.rms1[no_pause])).all()
    assert (restored.rms1 < live.rms1).sum() == 1609
    final = waits.xs(30,level="phase")
    assert [final.min(),final.max()] == [18,20]
    for d, (lo,hi,r1,r2) in [(live,(309.7,311.0,11.3,11.3)), (restored,(340.5,348.2,47.1,6.0))]:
        f = d.xs(30,level="phase")
        temp = (917*1.26*(1.-f["mean"])/5.67e-8)**.25
        assert np.round([temp.min(),temp.max(),f.rms1.median(),f.rms2.median()],1).tolist() == [lo,hi,r1,r2]
    for mode, expected, score in [
        ("closed", [2980,20,0,0], [14.6,10.5,7.8,2.8]),
        ("separate", [1030,719,627,624], [31.9,29.4,28.8,28.6])]:
        z = steps[steps.evolution.eq(mode)].set_index(["seed","phase"])
        i, j = z.dim_completed, z.bright_completed
        assert [(i.eq(a)&j.eq(b)).sum() for a,b in [(9,9),(9,0),(0,9),(0,0)]] == expected
        assert ((i+j).xs(30,level="phase") == (18 if mode == "closed" else 0)).all()
        e = pd.DataFrame({n: np.sqrt(((z[f"dim{n}"]-TEMPERATURE)**2
                         + (z[f"bright{n}"]-TEMPERATURE)**2)/2) for n in TIMES})
        assert pooled(e).median().round(1).tolist() == score
        print("Unprepared steps", mode, "both/dim only/bright only/neither", expected,
              "physical RMS", score)


def check_persistence():
    """Table 4A counts populations. Table 4B counts repeated trials in a different sample."""
    experiments = archive.args.repo / "experiments"
    histories = pd.read_csv(experiments / "controls/data/histories.csv")
    exposure = histories.loc[histories.arm == "exposure"]
    for history, counts in {"gradual": (17, 8), "late": (75, 18), "full": (100, 98)}.items():
        sample = exposure.loc[exposure.history == history]
        assert len(sample) == sample.seed.nunique() == 100
        assert (sample.longest.gt(0).sum(), sample.longest.gt(10).sum()) == counts

    expected = {
        "0.36": {"both": (0, 0), "no competition": (4, 0), "no communication": (1413, 1113)},
        "0.63": {"both": (0, 0), "no competition": (3000, 81), "no communication": (1616, 493)},
    }
    for amp, arms in expected.items():
        trials = pd.read_csv(experiments / f"persistence/data/failure_{amp}.csv.gz")
        assert trials.amplitude.eq(float(amp)).all() and set(trials.arm) == set(arms)
        for arm, counts in arms.items():
            sample = trials.loc[trials.arm == arm]
            assert not sample.duplicated(["seed", "phase"]).any()
            assert len(sample) == 3000 and sample.seed.nunique() == 100
            assert set(sample.phase) == set(range(30))  # (t + 1) modulo the period
            strict = sample.first_miss.between(0, 29)
            lenient = sample.longest_gap.gt(10)
            assert not (lenient & ~strict).any()
            assert (strict.sum(), lenient.sum()) == counts
            if amp == "0.63" and arm == "no competition":
                assert sample.longest_gap.ge(10).sum() == 1661
    print("Table 4: 300 exposure histories and 18,000 phase trials match both criteria.")


def check_eligibility(data):
    """Distinguish losing one potential parent from losing every one."""
    frame = pd.read_csv(data/"eligibility.csv.gz")
    index = ["seed","phase","evolution","test","cycle"]
    assert len(frame)==42000 and not frame.duplicated(index).any()
    x = frame.set_index(index).sort_index()
    counts = x[[f"n{i:02d}" for i in range(1,31)]].to_numpy()
    assert counts.shape==(42000,30) and 0<=counts.min()<=counts.max()<=8000
    np.testing.assert_array_equal(counts.max(axis=1),x.max_eligible)
    np.testing.assert_array_equal(counts.min(axis=1),x.min_eligible)
    np.testing.assert_array_equal((counts<8000).sum(axis=1),x.any_ineligible)
    np.testing.assert_array_equal(((counts>0)&(counts<800)).sum(axis=1),x.below_800)
    np.testing.assert_array_equal((counts==0).sum(axis=1),x.all_hot+x.all_cold)
    assert not (x.all_hot.gt(0)&x.all_cold.gt(0)).any()
    assert np.array_equal(x.first_blocked,np.where((counts==0).any(1),1+(counts==0).argmax(1),0))
    done = np.logical_and.accumulate((counts>0).all(axis=1).reshape(-1,2),axis=1).flatten()
    assert np.array_equal(x.status.eq("completed"),done)
    assert np.array_equal(x.rms_if_completed.notna(),done)
    assert x.loc[~x.status.eq("completed") & x.first_blocked.eq(0),"status"].eq("not_reached").all()
    base = pd.read_csv(data/"feedback_cycles.csv.gz").set_index(index[:-1]).sort_index()
    for c in (1,2):
        check=x.xs(c,level="cycle")
        assert check.index.equals(base.index)
        np.testing.assert_allclose(check.rms_continuation,base[f"rms{c}"],atol=1e-9,rtol=0.)
    main = frame[frame.evolution.ne("thermal") & frame.test.ne("thermal")]
    assert len(main)==24000 and main.any_ineligible.gt(0).all()
    live = main.loc[main.test.eq("closed")].set_index(["seed","phase","cycle"])
    on=live[live.evolution.eq("closed")].sort_index()
    off=live[live.evolution.eq("separate")].sort_index()
    assert on.index.equals(off.index)
    assert on.min_eligible.groupby(level="cycle").min().tolist()==[3642,3776]
    fail=off[off.status.eq("failed")]
    assert len(fail)==1412 and fail.first_blocked.eq(1).all()
    assert fail.all_hot.gt(0).sum()==982 and fail.all_cold.gt(0).sum()==430
    assert (fail.all_hot+fail.all_cold).gt(10).sum()==1113
    survived=off[off.status.eq("completed")]
    assert survived.groupby(level="cycle").size().tolist()==[1588,1588]
    assert survived.min_eligible.groupby(level="cycle").min().tolist()==[1,6109]
    assert survived.index[survived.min_eligible.eq(1)].tolist()==[(12046,14,1)]
    assert survived.below_800.sum()==106 and survived.n01.lt(800).sum()==106
    assert (survived.xs(1,level="cycle").min_eligible>=800).sum()==1482
    for d, wanted in ((on.loc[survived.index],[11.3,11.3]),(survived,[7.2,6.3])):
        rms=d.rms_if_completed.pow(2).groupby(level=["seed","cycle"]).mean()**.5
        assert rms.groupby(level="cycle").median().round(1).tolist()==wanted
    print("All 42,000 cycle records checked, including the 1,412 failed starts and 106 with 1 to 799 parents.")


def check_long_tests(data):
    """S1.4 keeps the same pairs of uninterrupted starts at every cycle."""
    frame=pd.read_csv(data/"long_starts.csv.gz")
    index=["seed","phase","evolution","mutation","cycle"]
    assert len(frame)==73536 and not frame.duplicated(index).any()
    assert frame.period.eq(30).all() and frame.phase.between(1,30).all()
    assert frame.completed.isin([0,30]).all()
    assert frame.rms.isna().eq(frame.completed.eq(0)).all()
    lost=frame[frame.rms.isna()]
    assert len(lost)==576 and lost.evolution.eq("separate").all() and lost.cycle.eq(1).all()
    keys=["seed","phase"]
    off=frame[frame.evolution.eq("separate")]
    on=frame[frame.evolution.eq("closed")]
    failures=lost[lost.mutation.eq(0)].set_index(keys).index
    assert failures.equals(lost[lost.mutation.eq(1)].set_index(keys).index)
    assert on.groupby(keys).size().eq(80).all() and len(on)==48000
    assert on.loc[on.cycle.eq(1)&on.mutation.eq(1)].groupby("phase").size().eq(20).all()
    valid=off[off.rms.notna()]
    assert valid.groupby(keys).size().eq(80).all() and len(valid)==24960
    assert valid.groupby("seed").phase.nunique().agg(["min","max"]).tolist()==[2,4]
    pairs=valid.merge(on,on=keys+["cycle","mutation"],validate="one_to_one",suffixes=("_off","_on"))
    assert len(pairs)==24960
    wins=pairs.loc[pairs.mutation.eq(1)].copy()
    n=wins.rms_off.lt(wins.rms_on).groupby(wins.cycle).sum()
    assert n.loc[1]==311 and n.loc[2:10].eq(312).all()
    key=["mutation","cycle","seed"]
    use=[1,2,10,19,20,40]
    def per_population(field,exponent):
        x=pairs[field].pow(exponent).groupby([pairs[k] for k in key]).mean().pow(1/exponent)
        return x.groupby(level=[0,1]).median().unstack().loc[:,use]
    for field,want in {
        "rms_off":[[6.98,6.25,8.20,9.42,9.51,10.01],[6.94,6.29,8.94,11.23,11.32,11.37]],
        "rms_on":[[11.27,11.28,11.30,11.29,11.28,11.26],[11.26,11.26,11.25,11.23,11.22,11.21]]
    }.items():
        np.testing.assert_array_equal(per_population(field,2).round(2).values,want)
    for field,want in {
        "sd_off":[.381,.369,.265,.214,.213,.218],
        "sd_on":[.194,.196,.202,.208,.209,.216]
    }.items():
        np.testing.assert_array_equal(per_population(field,1).loc[1].round(3).values,want)

    p=pd.read_csv(data/"period_starts.csv.gz")
    assert len(p)==2000 and not p.duplicated(["seed","period","phase","evolution"]).any()
    assert p.mutation.eq(1).all() and p.cycle.eq(1).all()
    assert p.groupby(["period","evolution","seed"]).size().eq(10).all()
    assert set(p.seed)==set(range(1,21))
    for period,count in zip((20,30,40,60,100),(67,100,120,120,160)):
        d=p[p.period.eq(period)]
        assert len(d)==400 and d.phase.mod(period//10).eq(0).all()
        failed=d[d.rms.isna()]
        assert len(failed)==count and failed.seed.nunique()==20
        assert failed.evolution.eq("separate").all() and failed.completed.eq(0).all()
        L=1.26+.36*np.sin(2*np.pi*np.arange(period)/period)
        gray=np.sqrt(np.mean((TEMPERATURE*((L/1.26)**.25-1.))**2))
        done=d[d.rms.notna()]
        assert done.completed.eq(period).all() and done.rms.lt(gray).all()
    print("S1.4. Checked 40 cycles, both mutation rules, 312 paired starts and all five periods.")


def check_cover(data):
    """Distinguish a failed replacement from a net loss of occupied sites."""
    histories = pd.read_csv(data / "cover_histories.csv")
    assert len(histories) == 80 and not histories.duplicated(["seed", "evolution"]).any()
    assert histories.minimum.between(1, 7999).all() and histories.final.eq(8000).all()
    assert histories.declines.gt(0).all() and histories.below_full.ge(histories.declines).all()
    for arm, cover, cycle, sd, rms, zeros in (
            ("closed", 61, 34, .196, 11.6, 10), ("separate", 57, 43, .340, 26.5, 15)):
        group = histories[histories.evolution.eq(arm)]
        assert set(group.seed) == set(range(1, 41))
        assert round(100 * group.minimum.median() / 8000) == cover
        assert group.last_below_full.max() // 30 + 1 == cycle
        assert round(group.sd.median(), 3) == sd and round(group.rms.median(), 1) == rms
        assert group.zero_parents.gt(0).sum() == zeros

    trials = pd.read_csv(data / "cover_trials.csv")
    assert len(trials) == 1680 and trials.phase.between(1, 30).all()
    assert not trials.duplicated(["condition", "seed", "phase", "evolution"]).any()
    assert trials[["final1", "minimum2", "final2"]].eq(8000).all().all()
    assert trials[["declines2", "zero_parents2"]].eq(0).all().all()
    assert trials.minimum1.lt(8000).equals(trials.declines1.gt(0))
    assert trials.loc[trials.zero_parents1.gt(0), "minimum1"].lt(8000).all()
    for condition, seeds, offset, minimum, losses, partial in (
            ("founding", range(1, 41), 1, 1711, 133, 10),
            ("test_only", range(12001, 12101), 0, 1555, 342, 36)):
        group = trials[trials.condition.eq(condition)]
        assert set(group.seed) == set(seeds) and len(group) == 12 * len(seeds)
        assert group.phase.sub(offset).mod(5).eq(group.seed.mod(5)).all()
        pairs = group.pivot(index=["seed", "phase"], columns="evolution", values="minimum1")
        assert pairs.groupby(level="seed").size().eq(6).all() and pairs.notna().all().all()
        assert pairs.closed.eq(8000).all() and pairs.separate.min() == minimum
        assert pairs.separate.lt(8000).groupby(level="seed").any().all()
        below = group[group.minimum1.lt(8000)]
        assert len(below) == losses and below.zero_parents1.eq(0).sum() == partial
    print("S1.4. Checked cover during 80 evolutionary histories and 1,680 two-cycle trials.")


def check_surface_area(data):
    """Match the same sample of adults across the three area treatments."""
    rows = pd.read_csv(data / "surface_area.csv")
    assert len(rows) == 40 * 13 and set(rows.seed) == set(range(12001, 12041))
    assert not rows.duplicated(["seed", "adults", "condition"]).any()
    assert rows.rms_with_pauses_K.gt(0).all()
    failed = rows.condition.eq("dark") & rows.adults.le(2000)
    assert rows.missed.gt(0).equals(failed) and rows.rms_K.isna().equals(failed)
    assert rows.first_missed.eq(0).equals(~failed)
    done = rows.loc[~failed]
    assert done.rms_K.equals(done.rms_with_pauses_K)
    for count, first, lo, hi in ((800, {3}, 54, 56), (2000, {3, 4}, 40, 46)):
        interrupted = rows.loc[failed & rows.adults.eq(count)]
        assert set(interrupted.first_missed) == first
        assert (interrupted.missed.min(), interrupted.missed.max()) == (lo, hi)

    samples = rows.set_index(["seed", "adults", "condition"]).rms_K.unstack()
    baseline = samples.xs(8000, level="adults").whole
    assert len(baseline) == 40 and round(baseline.median(), 1) == 11.3
    assert rows.loc[rows.condition.eq("whole"), "ground"].isna().all()
    prev = baseline
    for n, full, gray, dark in ((6000, 11.2, 11.7, 11.9), (4000, 11.3, 12.6, 13.3),
                                (2000, 11.3, 13.9, None), (800, 11.2, 14.8, None)):
        matched = samples.xs(n, level="adults")
        assert len(matched) == 40 and (matched.gray > matched.whole).all()
        assert (matched.gray > prev).all()
        assert round(matched.whole.median(), 1) == full
        assert round(matched.gray.median(), 1) == gray
        if dark is None:
            assert matched.dark.isna().all()
        else:
            assert round(matched.dark.median(), 1) == dark
        prev = matched.gray
    assert rows.loc[rows.condition.eq("whole"), "cover"].eq(1).all()
    for arm, ground in (("gray", archive.GRAY), ("dark", .5)):
        trials = rows[rows.condition.eq(arm)]
        assert len(trials) == 160 and np.allclose(trials.ground, ground, atol=1e-12, rtol=0)
        assert trials.cover.eq(trials.adults / 8000).all() and trials.cover.lt(1).all()
    print("S1.4. Checked 40 populations at five sizes and 80 interruptions over darker ground.")


def check_regions():
    """Distinguish a shared climate in exposure from a western signal at test."""
    episodes = archive.experiment("regions/data/episodes.csv")
    events = episodes.query("date=='cycles' and batch in ['first','repeat']")
    both = archive.experiment("regions/data/responses.csv").query(
        "date=='cycles' and rule=='both' and seed<=506")
    light = archive.experiment("regions/data/placement.csv").query(
        "date=='cycles' and climate!='global'")
    k = ["climate","seed"]
    assert len(both)==1200 and both.groupby(k).sign.nunique().eq(2).all()
    results = (both.temp1-TEMPERATURE).abs().groupby([both.climate,both.seed]).max()
    df = events.set_index(k).join(results.le(archive.BAND).rename("passed"))
    df = df.join(both.groupby(k).wait10.max()).join(light.set_index(k).light_wait)
    assert df.index.is_unique and len(df)==600
    waits = df[["exposure_wait","prep_wait","wait10","light_wait"]]
    assert not waits.isna().any().any()
    df["continuous"] = waits.eq(0).all(axis=1)
    assert df.continuous.eq(df.exposure_wait.eq(0)).all()
    for climate, expected in {
        "shared":[(70,70,99),(62,61,99)], "separate":[(64,64,100),(54,54,100)],
        "donor":[(56,45,80),(55,43,79)]
    }.items():
        parts = df.loc[climate]
        if climate != "donor":
            assert parts.immediate.eq(0).all()
        for batch, counts in zip(["first","repeat"],expected):
            d = parts[parts.batch.eq(batch)]
            assert len(d)==100
            assert (d.continuous.sum(), d.passed[d.continuous].sum(), d.passed.sum()) == counts
        print("S6.2", climate, "uninterrupted, passed in subset, passed overall", expected)
    western = archive.experiment("competition/data/trials.csv.gz").query("stage=='cycle46'")
    assert len(western)==400 and western.groupby("seed").sign.nunique().eq(2).all()
    assert western.groupby("seed").E_masked.nunique().eq(1).all()
    passed = (western.T_live-TEMPERATURE).abs().groupby(western.seed).max().le(archive.BAND)
    assert passed.equals(df.loc["shared"].passed.sort_index()) and passed.sum()==198
    assert (western.T_masked-TEMPERATURE).abs().groupby(western.seed).max().gt(archive.BAND).all()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    args = parser.parse_args()
    archive.args = args
    check_speed()
    check_turnover(args.data)
    check_evolution(args.data)
    check_communication(args.data)
    check_persistence()
    check_eligibility(args.data)
    check_long_tests(args.data)
    check_cover(args.data)
    check_surface_area(args.data)
    check_regions()
    read = lambda filename: pd.read_csv(args.data / filename)
    lifetime = read("lifetimes.csv.gz")
    cols = [f"E{t}" for t in TIMES]
    dates = lifetime.set_index(["stage", "lifetime", "seed"])[cols].set_axis(TIMES, axis=1).sort_index()
    assert dates.index.is_unique and len(dates) == 83 * (47 + 121)
    missed = lifetime[lifetime.prep < 10]
    assert len(missed) == 4 and missed[cols].isna().all().all()
    assert lifetime.loc[lifetime.prep == 10, cols].notna().all().all()
    end = dates.loc[("exposure", 138)].sort_index()
    np.testing.assert_allclose(end, dates.loc[("withdrawal", 0)].sort_index(), atol=1e-9)
    print("Setting  E(0)  E(1)  E(2)  E(9) in K  Half at 2  Half at 9")
    for step, expected, counts in [
        (17, [10.9,9,8,4.6], [0,79]), (26, [8.9,5.5,3.8,1], [83,83]),
        (46, [9.1,2,1.3,1.9], [83,83]), (-36, [9,6.3,4.7,1.3], [22,83]),
        (-60, [9,7.5,6.4,2.4], [0,83]), (-144, [8.9,8.7,8.4,6.9], [0,0]),
        (-360, [8.9,8.8,8.6,7.7], [0,0])
    ]:
        key = ("exposure", 3*step) if step > 0 else ("withdrawal", -step)
        panel = dates.loc[key].sort_index()
        assert panel.index.equals(end.index)
        report(f"Cycle {step}" if step > 0 else f"Steady {-step}", panel, expected, counts)
    climate = archive.experiment("controls/data/consequence.csv")
    for rule, expected, counts in [
        ("closed", [9.1,2,1.3,1.9], [83,83]), ("held", [9.1,2,5,40], [9,0]),
        ("local", [9.1,2,4.5,36.8], [44,0]), ("return", [9.1,2,5,1.9], [9,83])
    ]:
        part = climate[climate.signal == rule]
        assert part.groupby(["seed","step"]).sign.nunique().eq(2).all()
        panel = np.sqrt(((part["T"] - TEMPERATURE)**2).groupby(
            [part.seed, part.step]).mean().unstack().loc[:, TIMES])
        assert panel.index.equals(end.index)
        if rule == "closed":
            np.testing.assert_allclose(panel, end, rtol=0, atol=1e-8)
        if rule in ("closed", "held"):
            dim = part[part.sign == -1].pivot(index="seed", columns="step", values="light_share")
            dark = 1 - dim.loc[:, [0, 1, 9]]
            assert dark.index.equals(end.index) and dark.notna().all().all()
            percent = (100 * dark.median()).round().tolist()
            assert percent == [40, 45, 47 if rule == "closed" else 76]
            print("Median percent dark at 0, 1, 9 after dimming", rule, percent)
        report(rule, panel, expected, counts)
    optics = read("optical_trials.csv.gz")
    assert len(optics) == 83*26*2
    assert optics.groupby(["seed","trial"]).sign.nunique().eq(2).all()
    for rule, expected, counts in [
        ("original", [9.1,2,1.3,1.9], [83,83]), ("random", [9.1,9.1,9.1,9.2], [0,0]),
        ("reversed", [9.1,14.6,20.3,np.nan], [0,None])
    ]:
        part = optics[optics.pairing == rule]
        trials = errors(part, ["seed","trial"], 2)
        assert trials.groupby(level="seed").size().eq(24 if rule == "random" else 1).all()
        panel = trials.groupby(level="seed").median()
        assert panel.index.equals(end.index)
        if rule == "original":
            np.testing.assert_allclose(panel, end, rtol=0, atol=1e-8)
        report(rule, panel, expected, counts)
    stops = optics.groupby(["pairing","sign","first_ineligible_at"]).size().to_dict()
    assert stops == {("reversed",-1,3):83, ("reversed",1,4):44, ("reversed",1,5):39}
    region = read("regional_steps.csv")
    assert not region.duplicated(["seed","stage"]).any()
    assert len(region) == 132*3
    for stage, expected, counts in [
        ("cycles", [9.1,2,1.4,2], [132,132]), ("steady", [9,8.8,8.6,7.8], [0,54]),
        ("mixed", [9,4.2,2.6,1.7], [132,132])
    ]:
        panel = region[region.stage == stage]
        assert panel.batch.value_counts().to_dict() == {"first":70, "repeat":62}
        report(stage, panel[cols].set_axis(TIMES, axis=1), expected, counts)
    regional = region.groupby(["batch","stage"]).E2.median().unstack().round(1)
    assert regional[["steady","mixed"]].values.tolist() == [[8,2.8],[8.7,2.4]]
    transfer = read("matched_transfer.csv.gz")
    assert len(transfer) == 83*2*48
    assert transfer.groupby(["seed","draw","probe"]).history.nunique().eq(2).all()
    for steady, expected in [(False, [[9.1,2.9,1.6,1.8], [9.1,8.9,8.7,7.8]]),
                             (True, [[0,.9,1.2,1.7], [0,.1,.1,.2]])]:
        trials = transfer[(transfer.probe == "steady") == steady]
        rms = errors(trials, ["seed","history"], 16 if steady else 32)
        exposed, control = [rms.xs(h, level="history") for h in ["gradual","weather"]]
        assert end.index.equals(exposed.index) and end.index.equals(control.index)
        for t in (2,9):
            assert ((exposed[t] > control[t]) if steady else (exposed[t] < control[t])).all()
        for history, panel, values in zip(("cycles","noise"), (exposed,control), expected):
            report(("No step " if steady else "New step ")+history, panel, values)
    survey = read("survey_tests.csv")
    assert len(survey) == 240 and survey.prep.eq(10).all()
    interrupted = survey[survey.measured == 0]
    assert len(interrupted) == 142 and interrupted.failure.eq("bright").all()
    assert interrupted.two.isna().all() and interrupted.first_failed_update.nunique() == 1
    assert survey.groupby("period").measured.sum().tolist() == [40,40,13,4,0,1]
    assert (2*survey.two <= survey.initial).groupby(survey.period).sum().tolist() == [40,0,0,0,0,0]
    print("All checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that verification remains enabled.")
    main()
