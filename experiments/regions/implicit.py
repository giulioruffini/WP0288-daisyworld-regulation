"""Reproduce the two regional tests of the next temperature in WP0288.

Regenerate the paired surfaces with planet.py, or check the published bounds
from the archived first moments. The two interventions use identical sites.
The west always senses the physical temperature. Only the eastern reading
or permission to recruit varies. No sampling of the test update is needed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import planet as p
from planet import sw
from run import FIRST, NEW, REPEAT

ADDITIONAL = range(1928801, 1928901)
HISTORIES = (*FIRST, *ADDITIONAL)
CLIMATES = ("shared", "separate")
ARCHIVE = Path(__file__).with_name("implicit.csv")
N, TARGET = sw.N, sw.TOPT
assert set(HISTORIES).isdisjoint((*NEW, *REPEAT))


def contribution(shades, reading):
    """Mean regional change in *planetary* albedo and number of regions paused."""
    here = shades.mean()
    local = reading + sw.Q * (here - shades)
    weights = np.maximum(0., 1 - sw.K * (local - TARGET)**2)
    if weights.sum() < 1e-9:
        return 0., 1
    recruit = np.average(shades, weights=weights)
    return (len(shades) // 10) * (recruit - here) / N, 0


def prepare(pair):
    seed, climate = pair
    population, train, record = p.expose(seed, climate)
    ready, prep = p.prepare(population, seed, climate, record)
    copies = [p.paint(ready, seed, sign) for sign in (-1, 1)]
    assert np.array_equal(copies[0][1], copies[1][1])
    assert np.array_equal(copies[0][0][2000:], copies[1][0][2000:])
    readings = [p.temperature(p.state(x)) for x in copies]
    assert readings[0] > readings[1]
    result = []
    for i, x in enumerate(copies):
        A, t = p.state(x), readings[i]
        west, pw = contribution(x[0], t)
        east, pe = contribution(x[1], t)
        other, po = contribution(x[1], readings[1-i])
        # The independent observer propagates expected frequencies by shade.
        expected = p.forecast(x, "both", horizon=1)[0]
        np.testing.assert_allclose(p.temperature(A+west+east), expected, atol=1e-10, rtol=0)
        coolest = min(t + sw.Q*(a.mean()-a.max()) for a in x)
        result.append(dict(seed=seed, climate=climate, training_pauses=train,
                           prep_pauses=prep, west_change=("dark", "light")[i],
                           initial=A, west=west, east=east, exchanged=other,
                           west_paused=pw, east_paused=pe, exchanged_paused=po,
                           coolest_K=coolest))
    return result


def bounds(df):
    """One row per prepared case and sign, with the three counterfactual means."""
    A = df.initial
    assert (A + p.R < 1).all() and (A >= p.R).all()
    assert (p.temperature(A-p.R) < 1.5*TARGET).all()
    # At most 800 losses and 800 births. Variance of each shade is at most 1/4.
    variance = sw.D / (2*N**2)
    shortfall = 1-A-p.R
    slack = p.temperature(A+p.R)/(4*shortfall)*np.sqrt(variance)
    squared_slack = 9*TARGET**2/(128*shortfall**2)*variance
    out = df.copy()
    out["start_K"] = abs(p.temperature(A)-TARGET)
    for name, gain in (("actual", df.east), ("held", 0.), ("exchanged", df.exchanged)):
        mu = A + df.west + gain
        assert (abs(mu-A) <= p.R).all()
        plug = abs(p.temperature(mu)-TARGET)
        out[name+"_lower_K"] = np.maximum(0., plug-slack)
        out[name+"_upper_K"] = plug+slack
        out[name+"_lower_K2"] = plug**2
        out[name+"_upper_K2"] = plug**2+squared_slack
    out["contraction_K"] = out.start_K-out.actual_upper_K
    out["actual_gain_K"] = out.held_lower_K-out.actual_upper_K
    out["exchange_cost_K"] = out.exchanged_lower_K-out.held_upper_K
    return out


def information(error):
    return 1+error*np.log2(error)+(1-error)*np.log2(1-error)


def report_medians(results):
    """Table S19. Round the two endpoints *outward* after taking the medians."""
    med = results.groupby(level="west_change").median()
    assert len(results) == 798
    rows = []
    for sign in ("dark", "light"):
        values = med.loc[sign]
        entries = [f"{values.start_K:.1f}"]
        for rule in ("actual", "held", "exchanged"):
            lo = np.floor(10*values[rule+"_lower_K"])/10
            hi = np.ceil(10*values[rule+"_upper_K"])/10
            entries.append(f"{lo:.1f}--{hi:.1f}")
        rows.append(entries)
    print("Table S19, western darkening & western lightening (K)")
    for name, dark, light in zip(("initial", "actual", "held", "exchanged"), *rows):
        print(f"{name} & {dark} & {light}")


def audit(frame):
    df = frame.set_index(["seed", "climate", "west_change"]).sort_index()
    assert df.index.is_unique
    index = pd.MultiIndex.from_product([HISTORIES, CLIMATES, ["dark", "light"]])
    assert df.index.equals(index.sort_values())
    assert df.groupby(level="seed").size().eq(4).all()
    assert (df.groupby(level=[0, 1])[["training_pauses", "prep_pauses"]].nunique() == 1).all().all()
    dark = df.xs("dark", level=2)
    light = df.xs("light", level=2)
    np.testing.assert_allclose(light.initial-dark.initial, 4000*p.PAINT/N, rtol=0, atol=1e-14)
    for d, opposite in ((dark, light), (light, dark)):
        np.testing.assert_allclose(d.exchanged, opposite.east, rtol=0, atol=1e-14)
        assert np.array_equal(d.exchanged_paused, opposite.east_paused)
    results = bounds(df)
    metrics = ["contraction_K", "actual_gain_K", "exchange_cost_K"]
    minima = results[metrics].groupby(level=[0, 1]).min()
    success = (minima > 0).all(axis=1)
    assert list(minima.index[~success]) == [(1928847, "separate")]
    # Count uninterrupted histories separately from the whole paired sample.
    missed = df[["training_pauses", "prep_pauses", "west_paused", "east_paused"]]
    continuous = missed.sum(axis=1).groupby(level=[0, 1]).sum() == 0
    assert continuous.groupby(level=1).sum().to_dict() == {"separate": 116, "shared": 131}
    assert success[continuous].all() and (df.west_paused+df.east_paused).sum() == 2
    exception = dark.loc[(1928847, "separate")]
    assert exception.west_paused == exception.east_paused == 1
    assert exception.coolest_K > TARGET + 1/np.sqrt(sw.K)
    assert exception.east == exception.west == 0
    margins = minima.loc[success].min()
    assert (margins > [6., 0.9, 0.68]).all()
    print("Both signs in each climate:", success.groupby(level=1).sum().to_dict())
    print("Uninterrupted through the test:", continuous.groupby(level=1).sum().to_dict())
    print("Lower bounds in K:", margins.to_dict())
    print("Coolest daisy in exception (K):", exception.coolest_K)
    retained = results.index.droplevel(2).isin(minima.index[success])
    report_medians(results[retained])
    paired = results.groupby(level=[0, 1]).mean().loc[success]
    # At a given exchange probability average over both signs, then take RMS.
    limits = []
    for side in ("upper", "lower"):
        correct = paired["actual_"+side+"_K2"]
        wrong = paired["exchanged_"+side+"_K2"]
        assert (correct < p.BAND**2).all() and (wrong > p.BAND**2).all()
        limits.append(((p.BAND**2-correct)/(wrong-correct)).min())
        rms12 = np.sqrt(.88*correct+.12*wrong)
        rms25 = np.sqrt(.75*correct+.25*wrong)
        print(side, "maximum RMS at 12%, minimum at 25% (K):", rms12.max(), rms25.min())
        assert rms12.max() < 8.72 < p.BAND < rms25.min()
    assert .1245 < limits[0] <= limits[1] < .131
    # Conditional on a prepared population, a sign decoder uses the intact
    # eastern albedo change. This is a different channel from the noisy input.
    up, down = dark.east[success], light.east[success]
    assert (up > 0).all() and (down < 0).all()
    error = (150/(2*N**2)*(up**-2+down**-2)).max()
    assert error < .01374 and information(error) > .895
    print("Bounds on worst-case threshold:", *limits)
    print("Input at 12% (bits), intact sign error and information bounds:",
          information(.12), error, information(error))
    return results.reset_index()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the results.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", type=Path, help="write newly prepared cases to a new CSV")
    parser.add_argument("--bounds", type=Path, help="save the per-trial bounds to a new CSV")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.regenerate:
        pairs = [(seed, climate) for seed in HISTORIES for climate in CLIMATES]
        with ProcessPoolExecutor(args.workers) as pool:
            cases = pd.DataFrame([row for rows in pool.map(prepare, pairs) for row in rows])
    else:
        cases = pd.read_csv(ARCHIVE, float_precision="round_trip")
    checked = audit(cases)
    if args.regenerate:
        cases.to_csv(args.regenerate, mode="x", index=False)
    if args.bounds:
        checked.to_csv(args.bounds, mode="x", index=False)
