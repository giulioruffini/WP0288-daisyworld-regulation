"""Verify the optical trials by following the ancestry of sites.

This check uses the archived starting population and the saved measurements.
It does not call the simulation's temperature, selection or reassignment code.
The single index at each site specifies both inherited traits.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

import cohorts as archive


def parents(a, u, light, rng, measure_only=False):
    """Compute actual temperature from reflectivity a and local offsets from u."""
    t = (917. * light * (1. - a.mean()) / 5.67e-8)**0.25
    local = t + 20. * (u.mean() - u)
    w = np.maximum(0., 1. - .003265 * (local - 295.5)**2)
    if w.sum() < 1.e-9:
        assert not w.any()
        return t, False, None, None
    if measure_only:
        return t, True, None, None
    dead = rng.choice(8000, 800, replace=False)
    cdf = np.cumsum(w / w.sum())
    selected = np.searchsorted(cdf / cdf[-1], rng.random(800), side="right")
    rng.standard_normal(800)  # Keep the stream aligned while mutation is off.
    return t, True, dead, selected


def trials(z, seed):
    rng = np.random.default_rng([288, seed, 52088])
    for _ in range(10):
        _, viable, dead, selected = parents(z, z, 1.26, rng)
        assert viable
        z[dead] = z[selected]
    yield -2, "original", z
    reversed_a = np.empty_like(z)
    reversed_a[np.argsort(z)] = np.sort(z)[::-1]
    yield -1, "reversed", reversed_a
    rng = np.random.default_rng([288, seed, 4401])
    for trial in range(24):
        yield trial, "random", z[rng.permutation(len(z))]


def verify(data):
    table = pd.read_csv(data / "optical_trials.csv.gz").set_index(
        ["seed", "trial", "sign"])
    assert table.index.is_unique
    assert len(table) == 83 * 26 * 2 and table.index.levels[0].size == 83
    # Each complete assignment has both signs at each scored date.
    # No random assignment passes, hence none of the per-population medians passes.
    for mode, step, n, passed in [
        ("original", 2, 83, 83), ("original", 9, 83, 83),
        ("random", 2, 1992, 0), ("random", 9, 1992, 0),
        ("reversed", 2, 83, 0), ("reversed", 9, 0, 0),
    ]:
        y = table.loc[table.pairing == mode, ["T0", f"T{step}"]] - 295.5
        errors = np.sqrt(((y.xs(-1, level="sign") ** 2) + (y.xs(1, level="sign") ** 2)) / 2)
        assert y.isna().groupby(level=["seed", "trial"]).sum().isin([0, 2]).all().all()
        paired = errors.dropna()
        assert len(paired) == n
        difference = 2 * paired[f"T{step}"] - paired.T0
        assert (difference <= 0).sum() == passed
        assert (difference.abs() > 1e-8).all()
    checks, missed, max_error = 0, 0, 0.
    with np.load(archive.blob(archive.GRAY_FILES + "trajectories.npz")) as states:
        for seed in table.index.unique("seed"):
            z = states[f"gradual_{seed}_population"]
            for trial, mode, a in trials(z, seed):
                for sign in (-1, 1):
                    rng = np.random.default_rng([288, seed, 52089])
                    expected = table.loc[(seed, trial, sign), :]
                    assert expected.pairing == mode
                    light = 1.26 * (1 + .12 * sign)
                    # All descendants jointly inherit the two traits of one
                    # ancestor from the prepared population.
                    idx = np.arange(8000)
                    for i in range(10):
                        t, viable, dead, selected = parents(
                            a[idx], z[idx], light, rng, measure_only=(i == 9))
                        err = abs(t - expected[f"T{i}"])
                        assert err <= 6.e-10, (seed, trial, sign, i, err)
                        max_error = max(max_error, err)
                        checks += 1
                        if not viable:
                            assert i == expected.first_ineligible_at
                            assert all(pd.isna(expected[f"T{j}"]) for j in range(i + 1, 10))
                            missed += 1
                            break
                        if i < 9:
                            idx[dead] = idx[selected]
                    else:
                        assert pd.isna(expected.first_ineligible_at)
    assert checks == 42286 and missed == 166
    print(checks, "temperatures checked,", missed, "interruptions.")
    print("Maximum difference after CSV rounding (K)", max_error)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with verification enabled (without -O).")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    archive.args = parser.parse_args()
    verify(archive.args.data)
