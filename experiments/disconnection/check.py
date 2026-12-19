"""Recalculate the temperature table and test the comparisons behind it."""

import numpy as np
import pandas as pd
from climate import GRAY, L0, N, Q, SIG, S, T, TARGET, HERE, NSEED, K, sense
from extend import BINS, DURATION, NEUTRAL, ORDER, LIFE
from measure import table

DATA = HERE / "data"
B = [f"b{k:02}" for k in range(BINS)]


def settled(census, windows):
    """Compare successive intervals at identical phases, in albedo units."""
    select = ["arm", "light", "phase", "seed"]
    a, b = [
        census[census.end == t].set_index(select).sort_index()
        for t in (DURATION - 1000, DURATION)
    ]
    assert a.index.equals(b.index) and a.samples.equals(b.samples)
    assert a.index.is_unique and len(a) == 7 * len(ORDER) * NSEED
    diffs = (a[B] - b[B]).cumsum(axis=1).div(a.samples * N * BINS, axis=0)
    # First average histograms across draws, then integrate the absolute CDF difference.
    pooled = diffs.groupby(level=select[:3]).mean().abs().sum(axis=1)
    dist = pooled.groupby(level=0).max()
    first = (
        windows[windows.end == DURATION - 1000].groupby(["arm", "light"]).rms.median()
    )
    second = windows[windows.end == DURATION].groupby(["arm", "light"]).rms.median()
    error = (second - first).abs().groupby(level=0).max()
    assert dist[list(ORDER[:4])].max() < 0.0013
    assert error[list(ORDER[:4])].max() < 0.17
    assert dist[list(ORDER[4:])].min() > 0.016
    print("Maximum changes from one interval to the next")
    print(
        pd.DataFrame({"albedo distance": dist, "median error in K": error})
        .dropna()
        .round(6)
    )
    # In a neutral trial the sampled mean at a given date is independent of the light.
    for arm in ORDER[4:]:
        df = windows[windows.arm == arm]
        assert df.groupby(["end", "seed"]).mean_A.nunique().max() == 1
        for period in (DURATION, NEUTRAL):
            sub = census[
                (census.arm == arm) & (census.end == period) & (census.phase == "all")
            ]
            assert sub.groupby("seed")[B].nunique().to_numpy().max() == 1
    later = windows[(windows.end == NEUTRAL) & (windows.light == "constant")].groupby(
        "arm"
    )
    assert round(later.mean_A.mean()["site"], 3) == 0.500
    assert list(later.mean_A.std().loc[["site", "lottery"]].round(3)) == [0.002, 0.099]


def earlier():
    """The first two cyclic rules repeat observations from the period study."""
    parent = HERE.parent
    prior = parent / "plateaus/data/periods.csv"
    old = pd.read_csv(prior).query("amp==50").copy()
    old["arm"] = old.arm.map({"coupled": "model", "isolated": "own"})
    old["light"] = old.period.map({1000: "slow", 40: "fast"})
    x = pd.read_csv(DATA / "repeated.csv")
    g = x.merge(old, on=["arm", "light", "seed", "block"], validate="one_to_one")
    assert len(g) == len(x) == len(old) == 640
    for field in ("rms", "end_A", "end_sd"):
        np.testing.assert_allclose(
            g[field + "_x"], g[field + "_y"], rtol=0.0, atol=2.0e-12
        )
    z = x.pivot(index=["seed", "block"], columns=["light", "arm"], values="rms")
    assert (z["slow", "own"] < z["slow", "model"]).all() and (
        z["fast", "own"] > z["fast", "model"]
    ).all()
    print(
        "Matched all 640 previously measured cycle blocks. The A/B ordering reversed for every seed in every block."
    )


def weights():
    """Recheck the comparison at fixed irradiance in S7.4."""
    a = GRAY + np.array([-0.04, 0.04])
    for rule in ORDER[:4]:
        delta = []
        for mean in (GRAY + 0.01, GRAY - 0.01):
            local = sense(rule, mean, a, L0, T(mean, L0))
            scores = 1 - K * (local - TARGET) ** 2
            assert np.all(scores > 0)
            delta.append(scores[1] - scores[0])
        if rule in ("model", "linked"):
            assert delta[0] < 0 < delta[1]
        else:
            assert delta[0] == delta[1]


def main():
    weights()
    w = pd.read_csv(DATA / "windows.csv")
    c = pd.read_csv(DATA / "counts.csv")
    p = pd.read_csv(DATA / "paired.csv")
    f = pd.read_csv(DATA / "last.csv")
    assert len(f) == NSEED * 7 * (len(ORDER) + 2)
    assert (f[B].sum(axis=1) == N).all() and (f[B] >= 0).all().all()
    early = pd.read_csv(DATA / "early.csv").groupby("arm").rms.median()
    assert early.site.round(1) == 0.3 and early.lottery.round(1) == 4.6
    assert (c[B].sum(axis=1) == N * c.samples).all()
    assert (c[B] >= 0).all().all()
    assert len(w[w.end == DURATION]) == len(ORDER) * NSEED * 5 + 5
    np.testing.assert_allclose(
        w.rms**2, (w.average_T - TARGET) ** 2 + w.sd_T**2, atol=1.0e-8, rtol=0.0
    )
    for age, name in [(DURATION, "table"), (NEUTRAL, "late_neutral")]:
        actual = table(w, p, age)
        expected = pd.read_csv(DATA / (name + ".csv"))
        pd.testing.assert_frame_equal(
            actual, expected, check_exact=False, atol=1.0e-10, rtol=0.0
        )
    values = table(w, p)
    assert round(p[p.arm == "gray"].signed_down.median()) == 55
    assert round(p[p.arm == "gray"].signed_up.median()) == -117
    assert list(table(w, p, NEUTRAL).steady.round(1)) == [22.4, 26.4]
    assert list(values.steady.round(1)) == [0.4, 0.2, 0.4, 1.4, 14.3, 21.1, 0.0]
    assert values.arm.tolist() == [*ORDER, "fixed"]
    assert values.halved.tolist() == [16] * 4 + [0] * 3
    assert values.still_half.tolist() == [16] * 3 + [0] * 4
    cols = ["steady", "step", "slow", "fast", "half_lifetimes"]
    print("Five columns in the order of the article")
    print(values[["arm", *cols]].round(1).to_string(index=False))
    cycles = w[(w.end == DURATION) & w.arm.isin(ORDER[:2])].pivot(
        index="seed", columns=["light", "arm"], values="rms"
    )
    assert (cycles["slow", "own"] < cycles["slow", "model"]).all() and (
        cycles["fast", "own"] > cycles["fast", "model"]
    ).all()
    phase = (
        c[(c.end == DURATION) & (c.light == "fast")]
        .groupby(["arm", "phase"])
        .mean_A.mean()
    )
    for arm, wanted in [("model", [0.37, 0.75]), ("own", [0.53, 0.62])]:
        assert [round(phase[arm, ph], 2) for ph in ("min", "max")] == wanted
    for key, n in [("slow", 4760), ("fast", 5000)]:
        here = w[(w.arm == "gray") & (w.light == key) & (w.end == DURATION)]
        assert len(here) == NSEED and (here.n_paused == n).all()
    rest = w[(w.arm != "gray") | (~w.light.isin(["slow", "fast"]))]
    assert (rest.total_paused == 0).all()
    # With one common albedo, x is the ratio of the mean-light temperature
    # to the target. Minimize E[(x u - 1)^2] over the two input multipliers u.
    u = np.array([0.88, 1.12]) ** 0.25
    x = u.mean() / (u**2).mean()
    bound = TARGET * np.sqrt(np.mean((x * u - 1) ** 2))
    assert 0 < 1 - SIG * (TARGET * x) ** 4 / (S * L0) < 1 and round(bound, 2) == 8.90
    blind = p[p.arm.isin(ORDER[4:])]
    assert blind.minimum.min() >= bound - 1.0e-10 and blind.initial.max() / 2 < bound
    assert (p[p.arm == "gray"].signed_down > 0).all() and (
        p[p.arm == "gray"].signed_up < 0
    ).all()
    assert round(GRAY + (T(GRAY, 0.88 * L0) - TARGET) / Q, 3) == 0.161
    assert round(1 - SIG * TARGET**4 / (S * 0.88 * L0), 3) == 0.575
    print(
        "Minimum paired error at a common albedo",
        bound,
        "K. One lifetime is",
        LIFE,
        "updates.",
    )
    settled(c, w)
    earlier()


if __name__ == "__main__":
    main()
