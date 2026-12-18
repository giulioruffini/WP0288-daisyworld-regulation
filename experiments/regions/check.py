"""Verify the WP0288 regional tables, arithmetic, eligibility and forecast scores."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import planet as p
from planet import sw
from run import FIRST, REPEAT, NEW
from score import scores

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def argument():
    edges = [1 - sw.SIG * (sw.TOPT + d) ** 4 / (sw.S * sw.L0)
             for d in (p.BAND, -p.BAND)]
    requirement = (1800 * 2 * p.PAINT - 500) / sw.N
    width = edges[1] - edges[0]
    assert requirement > width
    print("Band in albedo, width, minimum gap for equal eastern responses:",
          edges, width, requirement)
    return (requirement - width) / (3 / 8)


def prepare(folder):
    events = pd.read_csv(folder / "episodes.csv")
    trials = pd.read_csv(folder / "responses.csv")
    light = pd.read_csv(folder / "placement.csv")
    # Eight western trials after shared acquisition, four after the steady interval,
    # two for each of five other acquisition batches, eight for each new forecast history.
    assert len(trials) == 100 * (8 + 4 + 5 * 2 + 8)
    assert len(events) == 900 and len(light) == 1100
    assert not events.duplicated(["seed", "climate", "date"]).any()
    assert not trials.duplicated(["seed", "climate", "date", "sign", "rule"]).any()
    assert not light.duplicated(["seed", "climate", "date", "moved"]).any()
    assert (light.rapid == (2 * light.two <= light.initial)).all()
    for i in [0, 1, 2, 10]:
        trials[f"pass{i}"] = abs(trials[f"temp{i}"] - sw.TOPT) <= p.BAND
    return events, trials, light


def eligibility(events, trials, light):
    e = events.query('date == "cycles" and batch != "forecast"')
    a = trials.query('date == "cycles" and seed <= 506')
    l = light.query('date == "cycles" and climate != "global"')
    index = ["climate", "seed"]
    pair = a[a.rule == "both"].groupby(index).pass1.min()
    z = e.set_index(index).join(a.groupby(index).wait10.max()).join(pair)
    z = z.join(l.set_index(index)[["light_wait", "rapid"]])
    assert len(z) == 600
    waits = z[["exposure_wait", "prep_wait", "wait10", "light_wait"]]
    assert not waits.isna().any().any()
    z["continuous"] = (waits == 0).all(axis=1)
    assert (z.continuous == z.exposure_wait.eq(0)).all()
    for climate, outcomes in {
        "shared": [(70, 70, 99), (62, 61, 99)],
        "separate": [(64, 64, 100), (54, 54, 100)],
        "donor": [(56, 45, 80), (55, 43, 79)],
    }.items():
        for seeds, expected in zip((FIRST, REPEAT), outcomes):
            x = z.loc[climate].loc[list(seeds)]
            keep = x[x.continuous]
            obs = (len(keep), keep.pass1.sum(), x.pass1.sum())
            assert obs == expected and x.rapid.sum() == 100
            if climate != "donor":
                assert x.immediate.eq(0).all()
            print(climate, seeds[0], "starts, uninterrupted, passed among these, passed with pauses",
                  len(x), *map(int, obs))
    q = z.loc["shared"].loc[list(FIRST)]
    return q.index[q.continuous]


def communication(trials, keep):
    needed = argument()
    r = trials.query('climate == "shared" and date == "cycles" and seed < 407')
    assert set(r.seed) == set(FIRST) and len(r) == 800
    for name, a, b in [("both", 70, 70), ("masked", 0, 70), ("west", 0, 70), ("east", 0, 0)]:
        y = r[r.rule == name]
        main = y[y.seed.isin(keep)]
        assert not main.wait10.any()
        paired = main.groupby("seed")[["pass1", "pass2"]].min().sum()
        assert tuple(paired) == (a, b)
        print(name, "passed both signs in one and two updates", a, b)
        if name == "masked":
            assert main.pass1.sum() == 11
            for i in [0, 1, 2, 10]:
                assert y.groupby("seed")[f"east{i}"].nunique().eq(1).all()
        if name == "both":
            assert ((y.east1 - y.east0) * y.sign < 0).all()
            after = main.pivot(index="seed", columns="sign", values="east1")
            assert ((after[-1] - after[1]) >= needed - 1e-12).all()
    # With identical first western draws the difference between the two
    # temperature paths for a given sign must come from the east.
    def west(g):
        return (8 * (1 - sw.SIG * g.temp1**4 / (sw.S * sw.L0)) - 3 * g.east1) / 5
    initial = r.pivot(index=["seed", "sign"], columns="rule", values="temp0")
    assert initial.nunique(axis=1).eq(1).all()
    w = r.copy()
    w["west1"] = west(w)
    first = w.pivot(index=["seed", "sign"], columns="rule", values="west1")
    for rule in ["masked", "west"]:
        np.testing.assert_allclose(first.both, first[rule], rtol=0, atol=1e-12)


def arrangement(folder, events, light, keep):
    hist = pd.read_csv(folder / "profiles.csv")
    assert hist.seed.unique().tolist() == [323] and 323 in keep
    for (date, moved), g in hist.groupby(["date", "moved"]):
        counts = g.pivot(index="bin", columns="region", values="count")
        assert len(counts) == 50 and (counts.planet == counts.west + counts.east).all()
        assert (counts.west.sum(), counts.east.sum()) == p.SIZES
    planet = hist.query('date == "steady" and region == "planet"')
    assert planet.groupby("bin")["count"].nunique().eq(1).all()
    at = light[light.seed.isin(keep) & light.climate.eq("shared")]
    assert len(at) == 210 and at.light_wait.eq(0).all()
    steady = events.loc[events.seed.isin(keep) & events.date.eq("steady")]
    assert len(steady) == 70 and not steady[["steady_wait", "prep_wait"]].to_numpy().any()
    for when, moved, success in [("cycles", 0, 70), ("steady", 0, 0), ("steady", 1, 70)]:
        d = at[(at.date == when) & (at.moved == moved)]
        print(when, moved, "initial, after two, planetary gap, between-region share",
              d[["initial", "two", "planet_gap", "between"]].median().round(5).tolist())
        assert len(d) == 70 and d.rapid.sum() == success and d.planet_split.sum() == 70
    a = at.query('date == "steady" and moved == 0').set_index("seed")
    z = at.query('date == "steady" and moved == 1').set_index("seed")
    assert (a.west_split.sum(), a.east_split.sum()) == (37, 0)
    assert abs(a.planet_gap.median() - 22 / 30) < 1e-12
    assert (a.loc[323, "west_dark"], a.loc[323, "east_dark"]) == (0, 1)
    assert ((a.west_dark - a.east_dark).abs() == 1).sum() == 30
    np.testing.assert_allclose(a.initial, z.initial, rtol=0, atol=1e-12)
    assert (a.two > z.two).all()
    for c, expected in [("shared", (0, 100)), ("global", (34, 42))]:
        d = light[(light.climate == c) & (light.date == "steady")]
        assert tuple(d.groupby("moved").rapid.sum()) == expected
    o = pd.read_csv(folder / "objectives.csv")
    assert len(o) == 200 and not o.wait.any()
    assert (o.west * o.west_shift < 0).all() and (o.east * o.west_shift > 0).all()


def main(folder):
    events, trials, light = prepare(folder)
    keep = eligibility(events, trials, light)
    communication(trials, keep)
    arrangement(folder, events, light, keep)
    actual = pd.DataFrame(scores(folder))
    expect = pd.read_csv(folder / "scores.csv")
    pd.testing.assert_frame_equal(actual, expect, check_exact=False, rtol=1e-8, atol=1e-10)
    test = events[events.batch == "forecast"]
    assert set(test.seed) == set(NEW) and len(test) == 200
    assert test.groupby("date").exposure_wait.agg(lambda v: (v > 0).sum()).eq(38).all()
    assert tuple(actual.groupby("date").paused_through_horizon.max()) == (0, 100)
    print("All checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=DATA, nargs="?")
    main(parser.parse_args().folder)
