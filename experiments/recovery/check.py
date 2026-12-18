"""Verify the paired populations, reference histories and stated comparisons."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from history import NEW
from returns import HERE, STUDIES, LAST, LEVELS, ROBUST, SEEDS, STEPS, WAIT, sw

KEY = ["seed", "bright", "dim"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def agree(x, y, keys, columns):
    """Match both directions, including interrupted histories and missing values."""
    left, right = [d.set_index(keys)[columns].sort_index() for d in (x, y)]
    assert left.index.is_unique and right.index.is_unique
    pd.testing.assert_frame_equal(left.reset_index(), right.reset_index(),
                                  check_dtype=False, check_exact=True)


def swings(d):
    x = d.copy()
    for col, old in zip(("bright", "dim"), ("up", "down")):
        x[col] = x[old].map({v: k for k, v in LEVELS.items()})
    return x.dropna(subset=["bright", "dim"])


def track(df):
    return df[(df.bright == df.back_bright) & (df.dim == df.back_dim)]


def check_exposure(data):
    exp = data.query("arm=='exposure'")
    previous = swings(read(STUDIES / "exposure.csv"))
    assert len(exp) == 400 and set(exp.seed) == set(SEEDS)
    agree(exp, previous, KEY, ["steps", "sha256", "at_high", "high_count", "split", "rapid"])
    other = read(ROBUST / "data/asymmetric.csv").query(
        "hi == 1 and law == 'halves' and bright != .45").copy()
    for k in ("bright", "dim"):
        other[k] = (100 * other[k]).round().astype(int)
    agree(exp, other.assign(steps=other.first_miss), KEY, ["steps"])
    good = exp[exp.steps == STEPS].copy()
    agree(good, other[other.strict == 1], KEY, ["sha256", "at_high", "high_count"])
    assert len(good) == 369 and (good.split == 1).all() and (good.rapid == 1).all()
    assert (good.at_high > 0).all()
    medians = good.groupby(["bright", "dim"]).at_high.median()
    assert medians.to_dict() == {(40, 40): 61., (40, 50): 211.5,
                                 (50, 40): 110.5, (50, 50): 283.}
    assert good.at_limit_times.le(good.light_times).all()
    assert good.light_times.le(sw.N * LAST).all()
    good["all_pct"] = 100 * good.at_limit_times / (LAST * sw.N)
    good["light_pct"] = 100 * good.at_limit_times / good.light_times
    matched = good.groupby("seed").filter(lambda g: len(g) == 4)
    assert len(matched) == 4 * 74
    print("All 400 histories match both archives. All 369 final populations match.")
    for label, x in [("All completers", good), ("Same 74 seeds", matched)]:
        print(label)
        print(x.groupby(["bright", "dim"]).agg(
            n=("seed", "size"), boundary=("at_high", "median"),
            all_pct=("all_pct", "median"), light_pct=("light_pct", "median")))
    for name, count in (("all_pct", 73), ("light_pct", 71)):
        table = matched.pivot(index="seed", columns=["bright", "dim"], values=name)
        assert (table[40, 50] > table[50, 40]).sum() == count
        print(f"Smaller boundary fraction with the milder dim half, {name}, {count}/74")
    return good


def check_returns(data, good):
    before = data.query("arm=='before'")
    back = data.query("arm=='return'")
    agree(good, before, KEY, [])
    assert len(data) == 400 + len(before)*8
    assert (before.measured == 1).all() and (before.rapid == 0).all()
    assert (before.steps == WAIT).all()
    assert back.groupby(KEY).size().eq(4).all()
    assert not back.duplicated(KEY + ["back_bright", "back_dim"]).any()
    single = track(back)
    agree(good, single, KEY, [])
    old = swings(read(STUDIES / "abrupt.csv")).query("generation==@WAIT")
    own = single.merge(before[KEY + ["split"]], on=KEY, suffixes=("_end", ""))
    agree(own.query("bright==50 or dim==40"), old, KEY, ["split", "steps"])
    r = read(ROBUST / "data/reexposure.csv").query("updates==@WAIT").copy()
    symmetric = back.query("bright==dim and back_bright==back_dim")
    r["bright"] = r.exposure.map({v: k for k, v in LEVELS.items()})
    r["back_bright"] = r.amplitude.map({v: k for k, v in LEVELS.items()})
    r["dim"] = r.bright
    agree(symmetric, r, KEY + ["back_bright"], ["steps"])
    agree(before.query("bright==dim"), r.query("exposure==amplitude"), KEY,
          ["sha256", "split", "rapid", "initial", "two"])
    assert len(old) == 283 and len(r) == 366
    print(f"All {len(old)} original returns and {len(r)} symmetric comparisons agree.")
    print("Completed returns by exposure (rows) and returning cycles (columns)")
    print(back.assign(done=back.steps == LAST).pivot_table(
        index=["bright", "dim"], columns=["back_bright", "back_dim"],
        values="done", aggfunc="sum"))
    print("Each population returns to its own irradiance cycles.")
    for arm in ("return", "exact", "uniform", "steady"):
        rows = single if arm == "return" else data[data.arm == arm]
        agree(good, rows, KEY, [])
        complete = rows.steps == LAST
        assert rows[complete].measured.eq(1).all()
        assert rows[~complete].rapid.isna().all()
        print(arm, "in order (+40,-40), (+40,-50), (+50,-40), (+50,-50)")
        summary = rows.assign(done=complete).groupby(["bright", "dim"])[
            ["done", "split", "rapid"]].sum().astype(int)
        print(summary.values.tolist())
        if arm == "uniform":
            assert rows.steps.max() == 6
        if arm == "steady":
            assert complete.all() and not rows.rapid.any() and not rows.split.any()
        if arm == "return":
            assert summary.values.tolist() == [[56, 56, 56], [0, 0, 0], [46, 46, 46], [1, 1, 1]]
        if arm == "exact":
            assert summary.values.tolist() == [[17, 17, 10], [0, 0, 0], [8, 8, 7], [0, 0, 0]]
    assert not before[before.dim == 40].split.any()
    return single


def check_equal(e):
    original = read(ROBUST / "data/shared_only.csv")
    agree(e.query("growth=='living'"), original, ["seed", "amplitude"],
          ["first_miss", "missed", "rms", "sha256", "split"])
    assert len(e) == 600 and e.split.eq(0).all() and e.missed.gt(0).all()
    pairs = e.pivot(index=["seed", "amplitude"], columns="growth", values="replacements")
    assert len(pairs) == 300 and pairs.min(axis=1).sum() == 282506
    assert (pairs.gray != pairs.living).sum() == 289
    expected = {"gray": [15.4, 21.8, 27.8], "living": [15.5, 21.8, 27.8]}
    for growth, values in expected.items():
        cell = e[e.growth == growth].groupby("amplitude")
        assert cell.size().eq(100).all()
        assert cell.rms.median().round(1).tolist() == values
    print("Median living-planet error in kelvin at zero patch contrast")
    print(e.groupby(["growth", "amplitude"]).rms.median().round(1))
    print("Paired replacement batches", int(pairs.min(axis=1).sum()))


def check_history(h, data, single):
    from paired import compare
    assert len(h) == 2800 and set(h.seed) == set(SEEDS) | set(NEW)
    exp, before, after = [h[h.stage == s] for s in ("exposure", "before", "return")]
    assert len(exp) == 400 and exp.steps.eq(STEPS).all() and exp.measured.eq(1).all()
    assert exp.rapid.eq(exp.history.eq("cycles")).all() and exp.split.eq(exp.rapid).all()
    assert len(before) == 800 and not before.rapid.any() and not before.split.any()
    assert before.measured.eq(1).all() and set(before.wait) == {WAIT, sw.LENGTH}
    initial = before[before.wait.eq(WAIT) & before.seed.isin(SEEDS)]
    assert initial.groupby("history").sd.median().round(3).to_dict() == {
        "cycles": .089, "control": .070}
    assert before[before.wait == sw.LENGTH].gray.eq(1).all()
    assert len(after) == 1600 and after.steps.le(LAST).all()
    for flag in ("rapid", "measured", "split"):
        assert after[after.steps == LAST][flag].eq(1).all()
        assert after[after.steps < LAST][flag].isna().all()
    fields = ["steps", "sha256", "split", "rapid", "two"]
    for stage, x in (("exposure", exp), ("before", before[before.wait == WAIT]),
                     ("return", after[(after.wait == WAIT) & (after.matched == 0)])):
        other = single if stage == "return" else data[data.arm == stage]
        agree(x[x.seed.isin(SEEDS) & x.history.eq("cycles")],
              other.query("bright==40 and dim==40"), ["seed"], fields)
    counts = []
    print("Cohort, withdrawal in updates, matched mean, counts in exposed and controls,")
    print("discordant pairs, difference in percentage points, 95% paired bootstrap limits")
    for seeds in (SEEDS, NEW):
        for wait in (WAIT, sw.LENGTH):
            for m in (0, 1):
                subset = after[after.seed.isin(seeds) & after.wait.eq(wait) & after.matched.eq(m)]
                record = compare(subset.assign(done=subset.steps == LAST), "done", seeds[0])
                counts.append(record[:4])
                print(seeds[0], wait, m, record)
    assert counts == [(56,13,45,2), (56,10,48,2), (8,15,5,12), (9,13,3,7),
                      (54,13,42,1), (52,9,44,1), (8,9,3,4), (7,8,4,5)]


def check_course(c, h):
    from course import BINS, DATES
    from paired import compare
    keys = ["seed", "history", "wait"]
    assert set(c.seed) == set(SEEDS) | set(NEW)
    assert set(c.wait) == set(DATES) and set(c.history) == {"cycles", "control"}
    assert len(c) == len(DATES)*400 and not c.duplicated(keys).any()
    bins = [f"bin{i:02}" for i in range(BINS)]
    hist = c[c.wait == WAIT][bins].to_numpy(dtype=float)
    assert hist.shape == (400, BINS) and (hist >= 0).all()
    assert np.equal(hist, np.rint(hist)).all() and np.all(hist.sum(axis=1) == sw.N)
    assert c.loc[c.wait != WAIT, bins].isna().all().all()
    x = c[c.wait.isin([WAIT, sw.LENGTH])]
    fields = ["sha256", "split", "rapid", "sd", "two"]
    agree(x, h[h.stage == "before"], keys, fields)
    agree(c[c.wait == 0], h[h.stage == "exposure"], keys[:2], fields)
    replayed = h[(h.stage == "return") & (h.matched == 0)].copy()
    replayed = replayed.add_prefix("recorded_").rename(
        columns={"recorded_" + k: k for k in keys})
    agree(x, replayed, keys, ["recorded_" + k for k in ("steps", "sha256", "split", "rapid")])
    print("New irradiance fluctuations, paired comparisons")
    fresh = []
    for seeds in (SEEDS, NEW):
        for wait in (WAIT, sw.LENGTH):
            pair = x[x.seed.isin(seeds) & x.wait.eq(wait)]
            assert pair.fresh_steps.between(0, LAST).all()
            complete = pair.fresh_steps.eq(LAST)
            assert pair.fresh_rapid.notna().equals(complete)
            record = compare(pair.assign(done=complete), "done", seeds[0])
            fresh.append((record[0], record[1], int(pair.fresh_rapid.sum())))
            print(seeds[0], wait, record, "rapid among finishers",
                  int(pair.fresh_rapid.sum()), "/", int(complete.sum()))
    assert fresh == [(54, 10, 63), (10, 12, 22), (59, 10, 69), (8, 5, 13)]
    print("All 25 withdrawal dates and all 400 histograms verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for data verification.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    args = parser.parse_args()
    d = read(args.data / "returns.csv")
    ordinary = check_returns(d, check_exposure(d))
    check_equal(read(args.data / "equal.csv"))
    history = read(args.data / "history.csv")
    check_history(history, d, ordinary)
    check_course(read(args.data / "course.csv"), history)
    print("All checks passed.")
