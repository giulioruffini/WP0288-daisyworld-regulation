"""Verify the canopy distributions, response times and horizons from the archive."""

from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd

from step import LIGHT, s
from measure import discrepancy, distributions, w1, window

HERE = Path(__file__).resolve().parent


def read(data, name):
    return pd.read_csv(data / (name + ".csv"))


def close(actual, expected, tolerance=1.0e-10):
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tolerance)


def steps(data):
    summary = read(data, "average")
    t = read(data, "audit")
    assert len(t) == 256 and t[t.arm != "reference"].first_half.notna().all()
    assert len(t.drop_duplicates(["arm", "seed", "start", "sign"])) == len(t)
    h = t.groupby(["arm", "start", "sign"]).first_half.median().unstack()
    close(h.loc["coupled", "direct"], [276, 275])
    close(h.loc["coupled", "grown"], [43, 51])
    close(h.loc["isolated", "grown"], [45, 49.5])
    z = read(data, "inheritance")
    assert len(z) == 128 and (z.first_half <= 100).all()
    key = ["arm", "sign", "seed"]
    test = t[t.start == "grown"].merge(z[z.mutation == 1], on=key, validate="one_to_one")
    assert len(test) == 64
    for col in ("initial", "e1", "e2", "e10", "e100", "first_half"):
        close(test[col + "_x"], test[col + "_y"])
    v = read(data, "trained")
    assert len(v) == 32 and (v.first_half == 1).all()
    assert (abs(v.e1) <= 0.5 * abs(v.initial)).all()
    with (
        np.load(data / "course.npz") as traces,
        np.load(data / "densities.npz") as p,
        np.load(data / "trained.npz") as b,
    ):
        for row in summary.itertuples():
            name = f"{row.arm}_{row.start}_{row.sign}"
            assert traces[name].shape == (16, 801, 6) and (p[name].sum(axis=-1) == s.N * 16).all()
            end = traces[name][:, window(3000, 4000)]
            close(end.mean(axis=(0, 1)), [row.mean, row.sd, row.error, row.p0, row.p1, row.split])
            close(np.mean(end[:, :, 2] ** 2) ** 0.5, row.rms)
            dist = distributions(p, name)
            close(discrepancy(dist[:, -2], dist[:, -1]), row.distance_windows)
            if row.arm in ("coupled", "isolated"):
                assert row.distance_windows < 0.00052 and row.distance_windows < row.split_half_95
        for sign in LIGHT:
            direct, grown = (
                distributions(p, f"coupled_{start}_{sign}")[:, -1] for start in ("direct", "grown")
            )
            trained = distributions(b, sign)
            assert discrepancy(trained[:, -2], trained[:, -1]) < 0.00052
            assert (
                max(discrepancy(l, r) for l, r in combinations((direct, grown, trained[:, -1]), 2))
                < 0.00054
            )
            other = distributions(p, "isolated_grown_" + sign)[:, -1]
            assert 0.037 < discrepancy(grown, other) < 0.039
            assert np.min(w1(grown, other)) > 0.035
            close(b[sign + "_trace"][:, 0, 0], s.OPT)
    print("Permanent steps and the audit of response times agree.")


def matched(data):
    tab = read(data, "matched")
    assert len(tab) == 64 and tab.first_half.notna().all()
    pivot = tab.pivot(index=["sign", "seed"], columns="arm", values="first_half")
    assert (pivot.gray < pivot.live).all()
    with np.load(data / "course.npz") as base, np.load(data / "matched.npz") as z:
        close(z["initial"], base["coupled_warm"][:, -1, :2])
        for sign, mult in LIGHT.items():
            copy = z[sign + "_gray_early"]
            actual = z[sign + "_live_early"]
            close(copy[:, 0], actual[:, 0])
            assert (copy[:, 0] * copy[:, 100] < 0.0).all()
            for arm in ("gray", "live"):
                name = sign + "_" + arm
                q = tab[(tab.sign == sign) & (tab.arm == arm)].sort_values("seed")
                e = z[name + "_early"]
                hit = abs(e) <= 0.5 * abs(e[:, [0]])
                assert hit.any(axis=1).all()
                close(q.first_half, hit.argmax(axis=1))
                albedo = z[name + "_albedo"][:, -200:]
                close(albedo.mean(axis=1), q["mean"])
                close(z[name + "_width"][:, -200:].mean(axis=1), q.sd)
                error = (s.S * s.L0 * mult * (1 - albedo) / s.SIG) ** 0.25 - s.TOPT
                close(error.mean(axis=1), q.error)
                close((error**2).mean(axis=1) ** 0.5, q.rms)
                counts = z[name + "_counts"]
                assert (counts.sum(axis=-1) == s.N * 200).all()
                a = counts / (s.N * 200)
                close(w1(a[:, 0], a[:, 1]), q.distance)
                assert discrepancy(a[:, 0], a[:, 1]) < 0.00065
    errors = tab.groupby(["arm", "sign"]).error.mean()
    close(errors, [-117.27, 54.75, 0.73, -0.93], 0.01)
    print("All 32 copies using the gray reference halved the error sooner and then overshot.")


def balance(data):
    tab = read(data, "balance")
    assert len(tab) == 32 and tab.residual.max() < 1.0e-9
    with np.load(data / "balance.npz") as z:
        for row in tab.itertuples():
            x = z[f"x_{row.cells}"]
            sign = "brighter" if row.irradiance > s.L0 else "dimmer"
            p = z[f"{row.arm}_{sign}_{row.cells}"]
            close(p.sum(), 1.0)
            close(
                [p @ x, (p @ (x - row.mean) ** 2) ** 0.5, p[0], p[-1]],
                [row.mean, row.sd, row.dark, row.white],
            )
    w = read(data, "width")
    close(w.gain, w.finite_difference)
    u = w[(w.cells == 4000) & (w.sign == "mean")].sort_values("arm")
    close(u.sd, [0.07033, 0.02230], 0.000005)
    close(u.gain * 1.0e5, [6.50, 6.83], 0.005)
    n = read(data, "neutral")
    z = n.query("cells==2000").set_index("lifetimes")
    close(z.loc[[400, 4000, 40000], "mean"], [0.625, 0.545, 0.500], 0.0005)
    print("The stationary distributions and response derivatives agree with the reported values.")


def relax(data):
    q = read(data, "relax")
    assert len(q) == 32 and q.radius.between(0.0, 1.0, inclusive="neither").all()
    assert q.fd.max() < 2.0e-8 and q.residual.max() < 1.0e-8
    close(q.predicted, q.observed, 2.0e-5)
    tab = q.pivot(index=["arm", "sign"], columns="cells", values="lifetimes")
    assert (tab[4000] - tab[2000]).abs().max() < 0.01
    close(tab.loc["coupled", 4000].values, [38.84, 38.84], 0.01)
    close(tab.loc["isolated", 4000].values, [7.09, 8.99], 0.01)
    m = q[(q.cells == 4000) & (q.arm == "coupled")]
    assert (m.change_mean < 1.0e-4 * m.change_width).all()
    n = read(data, "relax_neutral").set_index("cells")
    close(n.loc[4000, "lifetimes"], 3226, 0.5)
    close(n["mean"], 0.5, 1.0e-8)
    print("Stationary decay agrees with direct perturbation in all 32 grid calculations.")


def periods(data):
    p = read(data, "periods")
    d = read(data, "phases")
    assert len(p) == 1280 and len(d) == 80
    with np.load(data / "phases.npz") as hist:
        for name in hist.files:
            _, amp, period, arm = name.split("_")
            x = hist[name]
            assert (
                x.shape == (16, 10, 20, 100)
                and (x.sum(axis=-1) == s.N * (4000 // int(period))).all()
            )
            y = (x / x.sum(axis=-1, keepdims=True)).mean(axis=0)
            q = d[(d.amp == int(amp)) & (d.period == int(period)) & (d.arm == arm)].sort_values(
                "block"
            )
            close(w1(y, y[-1]).mean(axis=1), q.mean_distance)
    u = p[p.amp == 50].pivot(index=["period", "seed", "block"], columns="arm", values="rms")
    assert (u.loc[40, "coupled"] < u.loc[40, "isolated"]).all()
    assert (u.loc[1000, "coupled"] > u.loc[1000, "isolated"]).all()
    p = p[(p.amp == 12) & (p.arm == "reference")]
    b = read(data, "offset")
    a = b[(b.setting == "original") & (b.block <= 10)]
    for key in ["seed", "block", "rms", "end_sd", "end_A"]:
        close(p[key], a[key])
    close(p.groupby("block").rms.median().loc[[2, 10]], [32.5, 71.7], 0.05)
    print(
        "Phase histograms agree with the reported distances. The error rankings hold in all ten blocks."
    )


def continuations(data):
    v = read(data, "survival")
    assert len(v) == 216 and (v[v.arm == "clean"].completed_cycles == 1200).all()
    u = v[v.arm == "continued"]
    assert sum(u.completed_cycles >= 120) == 98 and sum(u.completed_cycles == 1200) == 28
    with np.load(data / "survival.npz") as z:
        for row in v.itertuples():
            a = z[f"main_{row.history}_{row.seed:03}_{row.arm}"]
            assert len(a) == row.completed_cycles == row.updates // s.PERIOD
    w = read(data, "waiting")
    assert len(w) == 108 and w.longest.max() == 14 and w.final_unfinished.sum() == 0
    assert (w.min_score > 0.35).all() and (w.initial_pass == 1).all() and (w.final_pass == 1).all()
    assert (w.measured == 1).all()
    events = read(data, "misses")
    assert len(events) == w.missed.sum() == 1765
    k = ["history", "seed"]
    first = events.sort_values("update").drop_duplicates(k)
    j = first.merge(u, on=k, validate="one_to_one")
    assert len(j) == 80 and (j.updates == j["update"]).all()
    assert (j.coolest > s.TOPT + 1 / np.sqrt(s.K)).all()
    assert j.phase.value_counts().to_dict() == {1: 47, 2: 30, 3: 3}
    q = read(data, "continuation")
    assert len(q) == 1080
    close(q.groupby("through").rms.median(), 13.3, 0.05)
    print(
        "All 108 populations resumed replacement or reproduced throughout, and retained rapid correction."
    )


def recordings(data):
    r = read(data, "recording")
    assert len(r) == 1600 and r.shade_hash.nunique() == 400
    assert not r.duplicated(["seed", "trained", "used", "match"]).any()
    for i in range(11):
        close(
            r[f"rms{i}"],
            np.sqrt(((r[f"dim{i}"] - s.TOPT) ** 2 + (r[f"bright{i}"] - s.TOPT) ** 2) / 2),
        )
    donors = r.query("trained=='shared'").set_index("seed").record_hash.to_dict()
    for row in r[r.trained == "replay"].itertuples():
        assert row.source != row.seed and donors[row.source] == row.source_hash
    for match, used in product(("light", "mean"), ("shared", "held")):
        x = r[(r.match == match) & (r.used == used)]
        if used == "shared":
            assert ((x.rms2 <= 0.5 * x.rms0) == x.trained.isin(["shared", "replay"])).all()
    e = r[(r.match == "mean") & (r.trained == "replay")].pivot(
        index="seed", columns="used", values=["rms2", "rms10"]
    )
    assert (e.rms2.held < e.rms2.shared).all() and (e.rms10.held > e.rms10.shared).all()
    held = r[(r.match == "mean") & (r.trained == "replay") & (r.used == "held")]
    assert (held.dim10 > s.TOPT).all() and (held.bright10 < s.TOPT).all()
    close(e.median(), [2.07, 3.65, 20.40, 0.72], 0.005)
    print("The error ranking at two updates reverses by ten in all 100 replay pairs.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    d = parser.parse_args().data
    for fn in (steps, matched, balance, relax, periods, continuations, recordings):
        fn(d)


if __name__ == "__main__":
    main()
