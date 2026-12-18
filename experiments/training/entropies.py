"""Compare the empirical entropies of light levels and individual shades.

A light reading is chosen uniformly in the last 540 updates of the exposure.
A daisy is chosen uniformly in a single population. The response itself is
always calculated from the original observations, without any binning.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np
import pandas as pd

from analysis import ARMS, HERE, RISE, SEEDS, STEPS, irradiance, load, moments, sw
from sources import ALL, LEVELS, entropy, rate, source


def shade_entropy(a, bins=40, offset=0.0):
    """Integer bin labels. A shade of one belongs to the last bin."""
    assert np.min(a) >= 0 and np.max(a) <= 1
    ix = np.floor(a * bins + offset).astype(int)
    if not offset:
        ix = np.minimum(ix, bins - 1)
    return entropy(np.bincount(ix))


def light_labels(level):
    """Bins centered on L0 with width 0.025 L0, extended to adjacent levels."""
    return np.floor((level / sw.L0 - 1) / 0.025 + 0.5).astype(int)


def block_histogram(one_cycle, length):
    """Treat the phase as uniform on the 30 positions, wrapping at the end."""
    blocks = np.array([np.roll(one_cycle, -d) for d in range(length)]).T
    return np.unique(blocks, axis=0, return_counts=True)[1]


def verify_cycles():
    # The 30 readings of the sinusoid take 15 distinct levels to machine precision.
    for arm, sign in (("smooth", 1), ("alternating", -1)):
        full = irradiance(arm, SEEDS[0])[RISE:STEPS].reshape(-1, 30)
        np.testing.assert_array_equal(full, np.tile(full[0], (18, 1)))
        x = full[0] / sw.L0 - 1
        np.testing.assert_allclose(np.sort(x), np.repeat(0.24 * LEVELS, 2), rtol=0, atol=1e-14)
        ids = light_labels(full[0])
        np.testing.assert_array_equal(block_histogram(ids, 1), np.full(15, 2))
        np.testing.assert_array_equal(block_histogram(ids, 2), np.ones(30, dtype=int))
        # Uniqueness of the pair implies uniqueness of any longer block.
        r = np.corrcoef(x, np.roll(x, 1))[0, 1]
        assert abs(r - sign * np.cos(2 * np.pi / 30)) < 1e-14
        print(arm, "15 levels, 30 ordered pairs, lag-one correlation", round(r, 6))


def measurements(folder):
    data = load(folder)
    for arm in ARMS:
        with np.load(folder / f"{arm}.npz") as f:
            end = f["final"]
        for index, seed in enumerate(SEEDS):
            L = irradiance(arm, seed)[RISE:STEPS]
            natural, matched, factor = data[arm, seed]
            index_L = light_labels(L)
            # Map irradiance to the reflectivity that would give T* at that instant.
            required = 1 - (1 - sw.OPT) * sw.L0 / L
            np.testing.assert_allclose(
                (sw.S * L * (1 - required) / sw.SIG) ** 0.25, sw.TOPT, rtol=0, atol=1e-11
            )
            yield dict(
                history=arm,
                seed=seed,
                light=entropy(np.unique(index_L, return_counts=True)[1]),
                required=shade_entropy(required),
                end=shade_entropy(end[index]),
                original=shade_entropy(natural),
                matched=shade_entropy(matched),
                chi=moments(matched)["chi"],
            )
    for seed in SEEDS:
        for i in [0, 1]:
            smooth, alternating = (data[key, seed][i] for key in ("smooth", "alternating"))
            for bins in (10, 20, 40, 80, 160, 320):
                for offset in (0.0, 0.25, 0.5, 0.75):
                    assert shade_entropy(smooth, bins, offset) > shade_entropy(
                        alternating, bins, offset
                    )


def check_noisy(folder):
    df = pd.read_csv(folder / "sources.csv", dtype={"rho": str})
    assert len(df) == len(ALL) * len(SEEDS)
    pairs = {}
    for amp, rho in ALL:
        label = "shuffle" if rho is None else str(rho)
        d = df[np.isclose(df.amplitude, amp) & (df.rho == label)].set_index("seed")
        assert list(d.index) == list(SEEDS)
        assert np.array_equal(d.skipped == 0, d.first_miss.isna())
        np.testing.assert_array_equal(
            d.loc[d.skipped > 0, "completed_until"], d.loc[d.skipped > 0, "first_miss"]
        )
        for stage in ("end", "original", "matched"):
            counts = np.array([np.fromstring(t, sep=" ", dtype=int) for t in d[stage + "_counts"]])
            assert counts.shape == (len(SEEDS), 40) and np.all(counts.sum(axis=1) == sw.N)
            np.testing.assert_allclose(
                [entropy(c) for c in counts], d[stage + "_entropy"], rtol=0, atol=1e-13
            )
            v = d[stage + "_sd"] ** 2
            chi = 2 * (sw.D / sw.N) * sw.K * sw.Q * v / (1 - sw.K * sw.Q**2 * v)
            np.testing.assert_allclose(chi, d[stage + "_chi"], rtol=0, atol=1e-14)
        for seed in SEEDS:
            levels = source(amp, rho, seed)
            if rho is not None and rho < 0:
                x = source(amp, -rho, seed) / sw.L0 - 1
                x[1::2] *= -1
                np.testing.assert_allclose(levels / sw.L0 - 1, x, rtol=0, atol=1e-14)
        if rho is not None:
            pairs[amp, rho] = d
        print(
            round(amp, 4),
            label,
            "uninterrupted",
            sum(d.skipped == 0),
            "median pauses",
            d.skipped.median(),
        )
    for (amp, rho), a in pairs.items():
        if rho >= 0:
            continue
        p = pairs[amp, -rho]
        ratio = a.matched_chi / p.matched_chi
        print(
            "Amplitude and persistence",
            round(amp, 4),
            -rho,
            "paired ratio",
            round(ratio.median(), 4),
            "larger",
            sum(ratio > 1),
            "of",
            len(ratio),
            "source rate",
            round(rate(rho), 6),
        )
        assert rate(rho) == rate(-rho)


def main(folder, out):
    verify_cycles()
    rows = list(measurements(folder))
    d = pd.DataFrame(rows)
    print(d.drop(columns="seed").groupby("history").median().loc[list(ARMS)].round(6))
    e = d.pivot(index="seed", columns="history", values="matched")
    diff = e.smooth - e.alternating
    assert (diff > 0).all()
    print("Paired median difference in bits", diff.median())
    ref = HERE / "data" / "entropies.csv"
    if out:
        with out.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if ref.is_file():
        pd.testing.assert_frame_equal(pd.read_csv(ref), d, check_exact=False, rtol=0, atol=1e-12)
    elif not out:
        raise FileNotFoundError(ref)
    check_noisy(folder)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, help="Write the light and shade comparisons to a new file.")
    opt = p.parse_args()
    main(opt.data, opt.out)
