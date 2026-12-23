"""Reproduce the fixed-temperature control in S1.4 with no irradiance input."""
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "daisyworld"))
from exposure_inputs import Mutations

DATA = Path(__file__).resolve().parents[1] / "controls" / "data" / "coupled.csv"


def final_shades(seed):
    """Use only the shade distribution and the random stream for this start."""
    n, deaths, steps = 8000, 800, 1380
    optimum, q, k = 295.5, 20., .003265
    founding_gray = 1 - optimum**4 * 5.67e-8 / (917. * 1.26)
    # The mean weight bound is attained by equal numbers at albedos 0 and 1.
    bound = 1 - k * q**2 / 4
    assert np.isclose(bound, .6735, rtol=0., atol=1e-14)
    a = np.full(n, founding_gray)
    rng = np.random.default_rng(seed)
    # Advance past the initialization and irradiance draws used in the paper.
    # No value from either set of draws enters the calculation.
    rng.normal(founding_gray, .02, n)
    rng.normal(size=steps)
    # Use the same precision for rare mutation draws as in the paired
    # exposures. No irradiance or population records enter this control.
    rng = Mutations(rng, seed)
    for _ in range(steps):
        # Keep the original order of floating-point operations for exact replay.
        local = optimum + q * (a.mean() - a)
        weights = np.maximum(0., 1 - k * (local - optimum)**2)
        total = weights.sum()
        assert total / n >= bound - 1e-14
        sites = rng.choice(n, deaths, replace=False)
        parents = rng.choice(n, deaths, p=weights / total)
        a[sites] = np.clip(a[parents] + rng.normal(0., .008, deaths), 0., 1.)
    return hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()


def verify():
    by_start = {s: {} for s in range(7, 107)}
    with DATA.open() as f:
        for row in csv.DictReader(f):
            if row["signal"] != "constant":
                continue
            seed, amp = int(row["seed"]), float(row["amplitude"])
            assert amp not in by_start[seed]
            assert row["strict"] == "1" and row["split"] == "0"
            by_start[seed][amp] = row["sha256"]
    for seed, recorded in by_start.items():
        assert set(recorded) == {.36, .504, .63}
        assert set(recorded.values()) == {final_shades(seed)}, seed
    print("All 100 replays without irradiance reproduce the 300 archived final populations.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for data verification")
    verify()
