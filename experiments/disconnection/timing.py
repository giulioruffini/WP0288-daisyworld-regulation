"""Measure the delay of albedo relative to the irradiance cycles in Table S20.

The phase is measured in scheduled updates. Divide by LIFE for daisy lifetimes.
The expected data directory contains the outputs of measure.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from climate import GRAY, HERE, K, L0, NSEED, P, Q, T, TARGET, sense
from extend import DURATION, LIFE, ORDER, levels, location


def weights_at_fixed_light():
    """Compute the change in the light parent's advantage with two surviving parents."""
    a = GRAY + np.array([-0.04, 0.04])
    s = a[1] - a[0]
    means = GRAY + np.array([0.01, -0.01])
    temp = T(means, L0)
    dT = temp[1] - temp[0]
    shifted = dT + Q * (means[1] - means[0])
    for rule, shift in zip(ORDER[:4], [shifted, 0, dT, 0], strict=True):
        local = np.stack(
            [sense(rule, A, a, L0, t) for A, t in zip(means, temp, strict=True)]
        )
        w = 1 - K * (local - TARGET) ** 2
        assert np.min(w) > 0
        diff = w[:, 1] - w[:, 0]
        np.testing.assert_allclose(diff[1] - diff[0], 2 * K * Q * s * shift, atol=1e-14)
        if rule in ("model", "linked"):
            assert diff[0] < 0 < diff[1]
        else:
            assert diff[0] == diff[1]
        print(
            rule,
            "light minus dark weight",
            diff.round(6),
            "ratio",
            (w[:, 1] / w[:, 0]).round(6),
        )


def harmonic(series, period):
    """Amplitude and lag of the first harmonic, relative to a sine starting at zero."""
    if len(series) % period or period <= 2:
        raise ValueError(
            "The fit needs whole cycles with at least three readings per cycle."
        )
    phase = series.reshape(-1, period).mean(axis=0)
    angle = 2 * np.pi * np.arange(period) / period
    x = 2 * (phase @ np.sin(angle)) / period
    y = 2 * (phase @ np.cos(angle)) / period
    return np.hypot(x, y), -np.arctan2(y, x) * period / (2 * np.pi)


def observations(paths):
    rows = []
    for key, period in P.items():
        light = levels(key)
        for rule in ORDER[:2]:
            for seed in range(NSEED):
                with np.load(location(paths, rule, key, seed)) as z:
                    assert not z["missed"].any()
                    a = z["mean"][:-1]
                assert len(a) == len(light)
                for start, end in [
                    (400, 1200),
                    (DURATION - 2000, DURATION - 1000),
                    (DURATION - 1000, DURATION),
                ]:
                    use = slice(start * LIFE, end * LIFE)
                    amp, delay = harmonic(a[use], period)
                    x, origin = harmonic(light[use], period)
                    np.testing.assert_allclose([x, origin], [0.63, 0], atol=1e-12)
                    err = T(a[use], light[use]) - TARGET
                    rows.append(
                        dict(
                            light=key,
                            arm=rule,
                            seed=seed,
                            start=start,
                            end=end,
                            lag=delay,
                            amplitude=amp,
                            rms=np.mean(err**2) ** 0.5,
                        )
                    )
    return pd.DataFrame(rows)


def review(vals, data):
    """Check time windows, paired comparisons, and the units and sign of the lag."""
    keys = ["arm", "light", "seed"]
    for period in P.values():
        u = np.arange(2 * period)
        for delay in (-1.25, 0, 3.75):
            signal = 0.63 + 0.2 * np.sin(2 * np.pi * (u - delay) / period)
            np.testing.assert_allclose(
                harmonic(signal, period), [0.2, delay], atol=1e-11, rtol=0
            )
    assert len(vals) == 12 * NSEED
    assert np.isfinite(vals[["lag", "amplitude", "rms"]]).all().all()
    assert (vals.lag > 0).all() and (vals.amplitude > 0).all()
    assert (vals.lag < vals.light.map(P) / 2).all()
    # The first window joins two equal, 400-lifetime blocks from S7.3.
    blocks = pd.read_csv(data / "repeated.csv").query("block <= 2")
    assert len(blocks) == 8 * NSEED
    by = blocks.pivot(index=keys, columns="block", values="rms")
    early = np.sqrt((by[1] ** 2 + by[2] ** 2) / 2)
    compared = vals.query("start == 400 and end == 1200").merge(
        early.rename("ref").reset_index(), on=keys, validate="one_to_one"
    )
    assert len(compared) == 4 * NSEED
    np.testing.assert_allclose(compared.rms, compared.ref, rtol=0, atol=1e-11)
    late = pd.read_csv(data / "windows.csv")
    compared = vals.query("end > 1200").merge(
        late, on=keys + ["start", "end"], validate="one_to_one"
    )
    assert len(compared) == 8 * NSEED
    np.testing.assert_allclose(compared.rms_x, compared.rms_y, rtol=0, atol=1e-11)
    for (key, end), sub in vals.groupby(["light", "end"]):
        paired = sub.pivot(
            index="seed", columns="arm", values=["lag", "amplitude", "rms"]
        )
        assert len(paired) == NSEED
        for field in ("lag", "amplitude", "rms"):
            smaller = paired[field, "model"] < paired[field, "own"]
            expected = (key == "fast") != (field == "amplitude")
            assert (smaller == expected).all(), (field, key, end)
    print(
        vals.groupby(["light", "end", "arm"])[["lag", "amplitude", "rms"]]
        .median()
        .round(5)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        type=Path,
        help="The disconnection/paths directory saved by the simulation.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="Write a new CSV alongside the regenerated repeated.csv and windows.csv.",
    )
    args = parser.parse_args()
    weights_at_fixed_light()
    frame = observations(args.paths)
    review(frame, args.save.parent if args.save else HERE / "data")
    if args.save:
        frame.to_csv(args.save, mode="x", index=False, float_format="%.14g")
