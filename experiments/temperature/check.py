"""Check every paired history, the original experiments, and the reported summaries."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from optimum import final_shades

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "controls" / "data"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def verify(data):
    # Worked example in Section 4.1. Increasing mean albedo leaves the focal shade fixed.
    a0 = 1 - 5.67e-8 * 295.5**4 / (917. * 1.26)
    cooling = 295.5 - (917. * 1.26 * (1 - (a0 + .01)) / 5.67e-8)**.25
    assert (round(cooling, 1), round(cooling - 20 * .01, 1)) == (2., 1.8)
    z = read(data / "histories.csv")
    conditions = ("closed", "gray", "thermal", "separate")
    original = z.query("series=='original'")
    keys = ["series", "amplitude", "seed"]
    assert len(z) == 2000 and not z.duplicated(keys + ["signal"]).any()
    assert set(z.signal) == set(conditions)
    assert z.groupby(keys).size().eq(4).all()
    assert z.groupby(keys).light_sha256.nunique().eq(1).all()
    assert z.groupby(keys).fixed_rms.nunique().eq(1).all()
    assert z[z.strict == 1].groupby(keys).draws_sha256.nunique().eq(1).all()
    assert z.groupby(keys[:2]).seed.nunique().eq(100).all()
    assert set(original.seed) == set(range(7, 107))
    assert set(z[z.series != "original"].seed) == set(range(12001, 12101))
    assert set(original.amplitude) == {.36, .504, .63}
    assert z[z.series != "original"].amplitude.eq(.36).all()
    assert z.strict.eq(z.missed.eq(0)).all() and z.strict.eq(z.first_miss.eq(1380)).all()
    assert z.split_checks.between(0, 541).all()
    assert (z.split_checks >= z.split).all()
    assert z.loc[z.split_checks.eq(541), "split"].eq(1).all()

    old = read(OLD / "coupled.csv").query("signal in @conditions")
    shared = ["amplitude", "seed", "signal"]
    values = ["first_miss", "strict", "missed", "tail_missed", "rms", "fixed_rms",
              "sha256", "split", "mean", "sd"]
    match = original.query("signal!='thermal'")
    assert len(match) == len(old) == 900
    pd.testing.assert_frame_equal(match.set_index(shared)[values].sort_index(),
                                  old.set_index(shared)[values].sort_index(), check_exact=True)

    # These within-history inequalities concern the variable light in this study.
    for arm, planet, local in (("closed", "current", "current"), ("gray", "gray", "current"),
                               ("thermal", "current", "gray"), ("separate", "gray", "gray")):
        m = z[z.signal == arm]
        assert m.planetary.eq(planet).all() and m.patch.eq(local).all()
        if planet == "current":
            assert (m.rms < m.fixed_rms).all()
        else:
            assert (m.rms > m.fixed_rms).all()

    # Each entry gives the uninterrupted count, final split count, sustained
    # split count and median temperature error, in kelvin.
    sine = z.query("series=='sine'")
    for arm, expected in {
        "closed": (100, 53, 12, 11.6), "gray": (98, 100, 94, 45.8),
        "thermal": (100, 37, 4, 11.5), "separate": (100, 98, 80, 28.4)
    }.items():
        v = sine[sine.signal == arm]
        assert (v.strict.sum(), v.split.sum(), v.split_checks.eq(541).sum(),
                round(v.rms.median(), 1)) == expected
        assert v.split_checks.min() > 0
    assert round(sine.fixed_rms.median(), 1) == 15.2
    assert sine.query("signal=='thermal'").split_checks.min() == 154
    assert sine.query("signal=='separate'").split_checks.min() == 515
    for series, final in (("original", 32), ("fresh", 33), ("sine", 98)):
        t = z.query("series==@series and amplitude==.36 and strict==1")
        held = t.query("signal=='separate'").set_index("seed")
        actual = t.query("signal=='thermal'").set_index("seed")
        assert len(actual) == 100 and len(held) == (100 if series == "sine" else 33)
        assert held.split.sum() == final
        assert actual.loc[held.index].draws_sha256.equals(held.draws_sha256)
        assert (actual.loc[held.index].rms < held.rms).all()
    # The table in S1.4 reports the original exposures, including pauses.
    # Two controls from the earlier study isolate a constant planetary
    # temperature in growth and the absence of local differences.
    optimum = read(OLD / "coupled.csv").query("signal=='constant'")
    uniform = read(OLD / "shared_only.csv")
    controls = pd.concat([optimum, uniform], ignore_index=True)
    assert controls.signal.value_counts().to_dict() == {"constant": 300, "shared": 300}
    assert controls.split.eq(0).all() and optimum.strict.eq(1).all()
    assert optimum.groupby("seed").sha256.nunique().eq(1).all()
    # This stream includes a tail draw that rounds differently on macOS and Linux.
    # Check all three amplitudes in the short run. The full run checks every seed.
    assert set(optimum.loc[optimum.seed == 63, "sha256"]) == {final_shades(63)}
    table = pd.concat([original, controls], ignore_index=True)
    assert not table.duplicated(shared).any()
    assert table.groupby(["amplitude", "seed"]).size().eq(6).all()
    assert table.groupby(["amplitude", "seed"]).fixed_rms.nunique().eq(1).all()
    rows = [*conditions, "constant", "shared"]
    for amp, expected in [(.36, [11.5, 40.2, 11.4, 31.1, 15.5, 15.5, 15.4]),
                          (.504, [12.3, 33.8, 12.0, 31.5, 21.9, 21.8, 21.8]),
                          (.63, [13.8, 32.2, 13.2, 29.9, 27.9, 27.8, 27.8])]:
        v = table[table.amplitude == amp]
        m = v.groupby("signal").rms.median()
        np.testing.assert_array_equal(np.round([m[k] for k in rows] +
                                               [v.fixed_rms.median()], 1), expected)
        if amp in (.504, .63):
            assert v[v.signal.isin(conditions)].split.eq(1).all()
    fixed = original.query("amplitude==.63 and planetary=='gray'")
    assert len(fixed) == 200 and fixed.strict.eq(0).all()
    print("All 21 median errors in Supplement S1.4 agree at the reported precision.")
    # Each record measures dispersion at the same 541 boundaries as the split score.
    b = read(data / "sensitivity.csv").merge(sine, on=["signal", "seed"], validate="1:1")
    assert len(b) == 200 and b.checks_30.eq(b.split_checks).all() and b.final_30.eq(b.split).all()
    medians = b.pivot(index="seed", columns="signal", values="median_sd")
    assert (medians.separate > medians.thermal).all()
    np.testing.assert_array_equal(medians.median().round(2), [.31, .17])
    for n, sustained, endings in ((20, [99, 0], [100, 16]), (30, [80, 4], [98, 37]),
                                  (40, [41, 1], [91, 42]), (60, [0, 0], [90, 37])):
        counts = b.pivot(index="seed", columns="signal", values=f"checks_{n}")
        assert list(counts.columns) == ["separate", "thermal"]
        np.testing.assert_array_equal(counts.eq(541).sum(), sustained)
        np.testing.assert_array_equal(b.groupby("signal")[f"final_{n}"].sum(), endings)
        if n == 60:
            np.testing.assert_array_equal((100 * counts.median() / 541).round(), [92, 74])
        assert counts.separate.median() > counts.thermal.median()
        assert counts.ge(1).all().all()
    phase = read(data / "phase.csv").set_index("update")
    np.testing.assert_array_equal(phase.index, np.arange(30))
    np.testing.assert_allclose(phase.loc[[0, 15], "light"], 1.26)
    np.testing.assert_allclose(phase.loc[[0, 15], "gray"], 295.5)
    for arm, temps in (("thermal", [309, 285]), ("separate", [337, 268])):
        actual = phase.loc[[0, 15], arm + "_temperature_50"]
        np.testing.assert_array_equal(actual.round(), temps)
    for col in ("thermal", "separate"):
        for field in ("albedo", "temperature"):
            u = phase[[f"{col}_{field}_{q}" for q in (10, 50, 90)]]
            assert np.all(np.diff(u, axis=1) >= 0)
    print("All 2,000 histories passed the pairing checks. All 900 earlier histories agree exactly.")
    v = z.assign(always=z.split_checks.eq(541), better=z.rms.lt(z.fixed_rms))
    print(v.groupby(["series", "amplitude", "signal"]).agg(
        {"strict": "sum", "split": "sum", "always": "sum", "better": "sum",
         "rms": "median", "fixed_rms": "median"}).round(2).to_string())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for data verification")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    verify(parser.parse_args().data)
