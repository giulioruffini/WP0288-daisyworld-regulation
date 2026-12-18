"""Reproduce the regional sensitivity, entropy and placement tests (Section 3.3 and S6.3).

Run without arguments to check the archived tables. With --replay FILE, reconstruct
each population from seed, rerun the light tests and save the checked rows in a
new CSV. All calculations use the model and trial routines in this directory.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import planet as p
from planet import sw
from run import light_trial

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ARCHIVE = HERE / "organization.csv"
AREA = np.array(p.SIZES) / sw.N
R = sw.D / sw.N


def entropy(count):
    """Empirical Shannon entropy per randomly sampled site in bits."""
    u = count[count > 0] / np.sum(count)
    return float(-np.sum(u * np.log2(u)))


def entropy_pair(counts):
    total = entropy(counts.sum(axis=0))
    conditional = AREA @ np.array([entropy(row) for row in counts])
    assert -1e-12 <= total - conditional <= entropy(AREA) + 1e-12
    return total, conditional


def diversity(sites):
    """Use both the two classes relative to founding gray and the 50 figure bins."""
    binary = np.array([[np.sum(a < sw.OPT), np.sum(a >= sw.OPT)] for a in sites])
    bins = np.array([np.histogram(a, bins=50, range=(0., 1.))[0] for a in sites])
    for c in (binary, bins):
        np.testing.assert_array_equal(c.sum(axis=1), p.SIZES)
    h2, h2_local = entropy_pair(binary)
    h50, h50_local = entropy_pair(bins)
    return dict(H2=h2, H2_given_region=h2_local, H50=h50, H50_given_region=h50_local)


def slope(sites, local_parents=True, local_offset=True):
    """Differentiate the expected albedo change at the optimum with exact inheritance."""
    offsets = [sw.Q * ((a.mean() if local_offset else p.state(sites)) - a) for a in sites]
    if not local_parents:
        sites, offsets = [np.concatenate(sites)], [np.concatenate(offsets)]
    chi = numeric = drift = 0.
    h = 1e-4
    for a, offset in zip(sites, offsets):
        weights = 1 - sw.K * offset**2
        assert weights.min() > 0, "Outside the positive-weight regime at the optimum"
        factor = R * len(a) / sw.N
        derivative = -2 * sw.K * offset
        parent = np.average(a, weights=weights)
        chi += factor * np.mean((a - parent) * derivative) / weights.mean()
        drift += factor * (parent - a.mean())

        def change(e):
            w = np.maximum(0, 1 - sw.K * (e + offset)**2)
            return np.average(a, weights=w) - a.mean()

        numeric += factor * (change(h) - change(-h)) / (2 * h)
        if local_parents and local_offset:
            x = a - a.mean()
            v, third = np.mean(x**2), np.mean(x**3)
            for e in (-5., -1., 0., 1., 5.):
                if (sw.K * (e + offset)**2 < 1).all():
                    numerator = sw.K * sw.Q * (2 * e * v - sw.Q * third)
                    denominator = 1 - sw.K * (e**2 + sw.Q**2 * v)
                    np.testing.assert_allclose(change(e), numerator / denominator,
                                               rtol=0, atol=1e-13)
    np.testing.assert_allclose(chi, numeric, rtol=0, atol=2e-11)
    return chi, drift


def g(v):
    return 2 * R * sw.K * sw.Q * v / (1 - sw.K * sw.Q**2 * v)


def sensitivity(sites):
    a = np.concatenate(sites)
    v = np.array([region.var() for region in sites])
    within = AREA @ v
    between = AREA @ np.array([(region.mean() - a.mean())**2 for region in sites])
    np.testing.assert_allclose(within + between, a.var(), rtol=0, atol=1e-14)
    ll, drift = slope(sites)
    pl, _ = slope(sites, local_parents=False)
    lp, _ = slope(sites, local_offset=False)
    pp, _ = slope(sites, local_parents=False, local_offset=False)
    np.testing.assert_allclose([ll, pl, pp], [AREA @ g(v), g(within), g(a.var())],
                               rtol=0, atol=1e-14)
    assert pl <= ll + 1e-14
    return dict(variance=a.var(), west_v=v[0], east_v=v[1], within=within,
                between_share=between/a.var(), drift=drift, chi=ll,
                chi_parents=pl, chi_offset=lp, chi_both=pp)


def first_action(sites, sign):
    """At the planetary albedo reference, compute the exact expected first change."""
    level = sw.L0 * (1 + sign * .12)
    total = p.state(sites)
    base = p.temperature(total, level)
    weights, temperatures = [], []
    expected = weighted = 0.
    for a in sites:
        t = base + sw.Q * (total - a)
        w = np.maximum(0, 1 - sw.K * (t - sw.TOPT)**2)
        assert w.sum() >= 1e-9
        weights.append(w)
        temperatures.append(t)
        factor = R * len(a) / sw.N
        expected += factor * np.mean((a-a.mean()) * (w-w.mean())) / w.mean()
        weighted += factor * (np.average(a, weights=w) - a.mean())
    np.testing.assert_allclose(expected, weighted, rtol=0, atol=1e-14)
    return expected, np.concatenate(temperatures), np.concatenate(weights)


def replay(seed):
    adults, pauses, readings = p.expose(seed, "shared")
    early, first = p.prepare(adults, seed, "shared", readings)
    h = p.streams(seed, 2)
    waits = sum(p.update(adults, h, sw.L0, mutate=True, climate="shared") for _ in range(360))
    original, prep = p.prepare(adults, seed, "shared", readings)
    assert pauses == first == waits == prep == 0
    a = np.concatenate(original)
    permutation = np.random.default_rng([288, 7641, seed]).permutation(len(a))
    z = a[permutation]
    np.testing.assert_array_equal(z, np.random.default_rng([288, 7641, seed]).permutation(a))
    np.testing.assert_array_equal(np.sort(a), np.sort(z))
    mixed = [z[:p.SIZES[0]], z[p.SIZES[0]:]]
    rows, reference = [], {}
    for stage, sites in [("cycles", early), ("steady", original), ("mixed", mixed)]:
        row = dict(seed=seed, stage=stage, **sensitivity(sites), **diversity(sites),
                   **light_trial(sites, seed, "shared"))
        if stage != "cycles":
            trial = light_trial(sites, seed, "global")
            row.update({"planet_" + k: v for k, v in trial.items()})
            for sign, label in ((-1, "dim"), (1, "bright")):
                action, t, w = first_action(sites, sign)
                row["expected_" + label] = action
                if stage == "steady":
                    reference[sign] = (t, w)
                else:
                    t0, w0 = reference[sign]
                    np.testing.assert_allclose(t0[permutation], t, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(w0[permutation], w, rtol=0, atol=1e-12)
        rows.append(row)
    return rows


def seeds():
    e = pd.read_csv(DATA / "episodes.csv")
    ids = e.query("batch=='first' and date=='steady' and climate=='shared' and exposure_wait==0")
    assert len(set(ids.seed)) == len(ids) == 70
    return ids.seed.tolist()


def verify(d):
    keep = seeds()
    obs = pd.read_csv(DATA / "placement.csv")
    original = obs.query("date=='steady' and climate=='global'")
    assert original.groupby("moved").rapid.agg(["size", "sum"]).values.tolist() == [[100,34],[100,42]]
    assert len(d) == 210 and d.light_wait.sum() == 0
    fields = ["seed", "initial", "one", "two", "rapid", "light_wait", "between"]
    for stage, group in d.groupby("stage"):
        date = "cycles" if stage == "cycles" else "steady"
        moved = int(stage == "mixed")
        selected = obs.query("climate=='shared' and seed in @keep and date==@date and moved==@moved")
        rows = group.rename(columns={"between_share": "between"})
        np.testing.assert_allclose(rows.sort_values("seed")[fields], selected.sort_values("seed")[fields],
                                   rtol=0, atol=1e-12)
        assert selected.planet_split.sum()==70
    stages = [d.loc[d.stage==s].set_index("seed").sort_index() for s in ("cycles","steady","mixed")]
    early, a, b = stages
    for x in stages:
        np.testing.assert_allclose(x.chi, AREA[0]*g(x.west_v)+AREA[1]*g(x.east_v), rtol=0, atol=1e-14)
        np.testing.assert_allclose(x.within, AREA[0]*x.west_v+AREA[1]*x.east_v, rtol=0, atol=1e-14)
        np.testing.assert_allclose(x.chi_parents, g(x.within), rtol=0, atol=1e-14)
        np.testing.assert_allclose(x.chi_both, g(x.variance), rtol=0, atol=1e-14)
        assert (x.rapid == (2*x.two <= x.initial)).all()
    same = ["initial", "variance", "chi_both", "H2", "H50"]
    np.testing.assert_allclose(a[same], b[same], rtol=0, atol=1e-12)
    assert (early.between_share < a.between_share).all() and (b.between_share < a.between_share).all()
    assert (early.H2_given_region > a.H2_given_region).all()
    assert (b.H2_given_region > a.H2_given_region).all()
    assert (a.chi>0).all() and (b.chi > a.chi).all()
    assert [int(x.rapid.sum()) for x in stages] == [70,0,70]
    assert (a.planet_light_wait==0).all() and (b.planet_light_wait==0).all()
    for x in [a,b]:
        assert (x.planet_rapid==(2*x.planet_two<=x.planet_initial)).all()
        np.testing.assert_allclose(x.initial,x.planet_initial,rtol=0,atol=1e-12)
    assert (a.planet_rapid.sum(), b.planet_rapid.sum()) == (1,70)
    assert (b.planet_two < a.planet_two).all()
    assert (b.expected_dim < a.expected_dim).all() and (a.expected_dim < 0).all()
    assert (b.expected_bright > a.expected_bright).all() and (a.expected_bright > 0).all()
    summary = d.assign(share=1-d.between_share, I2=d.H2-d.H2_given_region,
                       I50=d.H50-d.H50_given_region)
    columns = ["initial", "two", "share", "H2", "H2_given_region", "I2", "H50", "H50_given_region",
               "I50", "chi", "planet_two", "expected_dim", "expected_bright"]
    print(summary.groupby("stage")[columns].median().T[["cycles","steady","mixed"]].round(7))
    print("Medians of paired sensitivity ratios to original placement at steady light:")
    for name, result in [("Mixed", b.chi), ("Planetary parents", a.chi_parents),
                         ("Planetary offset", a.chi_offset), ("Both", a.chi_both)]:
        print(name, np.median(result/a.chi))
    print("Two-update successes, regional reference:", *(int(z.rapid.sum()) for z in stages))
    print("Planetary reference during test only:", int(a.planet_rapid.sum()), int(b.planet_rapid.sum()))
    print("All 70 pairs checked.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--replay", type=Path, help="New CSV for a full replay from seed.")
    opt = parser.parse_args()
    if opt.replay:
        with ProcessPoolExecutor(opt.workers) as pool:
            rows = pool.map(replay, seeds())
            df = pd.DataFrame([one for group in rows for one in group])
        verify(df)
        if ARCHIVE.exists():
            pd.testing.assert_frame_equal(df, pd.read_csv(ARCHIVE), check_exact=False,
                                          rtol=0, atol=1e-12)
        df.to_csv(opt.replay, index=False, mode="x")
    else:
        verify(pd.read_csv(ARCHIVE))
