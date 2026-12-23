"""Plot albedo and temperature at each phase of the cycles in Table S20."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from climate import HERE, P, NSEED, S, SIG, TARGET, L0, T
from extend import LIFE, DURATION, levels, location
from draw import GRID, TICK, plt, Line2D
from timing import harmonic

COUPLED = "#00776f"
ISOLATED = "#bc490d"
REFERENCE = "#51687d"
RULES = ("model", "own")
STYLES = ((COUPLED, "solid"), (ISOLATED, (0, (4, 1.8))))


def collect(paths):
    """Average over cycles at each phase, preserving each independent run."""
    rows = []
    length = LIFE * 1000
    for name, p in P.items():
        light = levels(name)[-length:]
        assert length % p == 0
        for arm in RULES:
            for seed in range(NSEED):
                with np.load(location(paths, arm, name, seed)) as z:
                    assert not z["missed"][-length:].any()
                    a = z["mean"][-length - 1 : -1]
                err = T(a, light) - TARGET
                A = a.reshape(-1, p).mean(axis=0)
                E = err.reshape(-1, p)
                # Retain the mean square separately to reconstruct RMS without
                # discarding within-phase variation.
                for j, (mean_a, mean_e, mse) in enumerate(
                    zip(A, E.mean(axis=0), (E**2).mean(axis=0), strict=True)
                ):
                    rows.append((name, arm, seed, j, mean_a, mean_e, mse))
    return pd.DataFrame(
        rows, columns=["light", "arm", "seed", "phase", "albedo", "error", "mse"]
    )


def validate(df, timing):
    """Recover the three primary measurements for every history from phase averages."""
    keys = ["light", "arm", "seed"]
    ref = timing[timing.end == DURATION].set_index(keys)
    assert len(df) == sum(P.values()) * len(RULES) * NSEED
    assert len(ref) == len(RULES) * len(P) * NSEED
    assert ref.index.is_unique and df.groupby(keys).ngroups == len(ref)
    for k, g in df.groupby(keys):
        period = P[k[0]]
        np.testing.assert_array_equal(g.phase, np.arange(period))
        amp, lag = harmonic(g.albedo.to_numpy(), period)
        np.testing.assert_allclose(
            [amp, lag, np.sqrt(g.mse.mean())],
            ref.loc[k, ["amplitude", "lag", "rms"]],
            atol=2e-10,
            rtol=0,
        )
        assert np.all(g.mse + 1e-10 >= g.error**2)
    # The reversal is visible at maximum irradiance, without fitting a harmonic.
    bright = df[df.phase == df.light.map(P) // 4]
    assert len(bright) == len(ref)
    e = bright.groupby(["light", "arm"]).error.mean()
    assert abs(e["slow", "own"]) < abs(e["slow", "model"])
    assert abs(e["fast", "own"]) > abs(e["fast", "model"])
    assert round(e["fast", "model"], 1) == 0.6 and round(e["fast", "own"], 1) == 33.1
    print("Temperature offsets in K at maximum light, averaged over runs", e)
    print("Matched the amplitudes, delays and RMS errors of all 64 cycle histories.")


def draw(df):
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 4.07), sharex="col", sharey="row")
    fig.subplots_adjust(
        left=0.126, right=0.969, bottom=0.158, top=0.771, wspace=0.115, hspace=0.17
    )
    refstyle = dict(color=REFERENCE, lw=1.05, ls=(0, (1.6, 1.9)))
    for col, (name, p) in enumerate(P.items()):
        length = p / LIFE
        ticks = np.linspace(0, length, 5)
        t = np.arange(p + 1) / LIFE
        light = L0 * (1 + 0.5 * np.sin(2 * np.pi * t / length))
        required = 1 - SIG * TARGET**4 / (S * light)
        top, bot = ax[:, col]
        top.set_title(f"{length:g} lifetimes per cycle", pad=17, fontsize=10.4)
        for phase, label in ((0.25, "Brightest"), (0.75, "Dimmest")):
            top.text(
                phase,
                1.02,
                label,
                transform=top.transAxes,
                ha="center",
                va="bottom",
                fontsize=9.0,
                color=TICK,
            )
        top.plot(t, required, **refstyle)
        bot.axhline(0, **refstyle)
        for i, a in enumerate((top, bot)):
            a.set_xlim(0, length)
            a.set_xticks(ticks)
            a.tick_params(axis="both", pad=3, labelsize=9.6)
            a.set_yticks([0.2, 0.4, 0.6, 0.8] if i == 0 else [-40, -20, 0, 20, 40])
            a.set_ylim(*((0.16, 0.85) if i == 0 else (-48, 48)))
            for x in ticks[1:-1]:
                a.axvline(x, color=GRID, lw=0.6, zorder=0)
        for arm, (color, ls) in zip(RULES, STYLES, strict=True):
            avg = (
                df[(df.light == name) & (df.arm == arm)]
                .groupby("phase")[["albedo", "error"]]
                .mean()
            )
            for field, a in zip(("albedo", "error"), (top, bot), strict=True):
                y = avg[field].to_numpy()
                a.plot(t, np.r_[y, y[0]], color=color, ls=ls, lw=1.65)
    ax[0, 0].set_ylabel("Planetary albedo", fontsize=9.7)
    ax[1, 0].set_ylabel("$T-T_*$ (K)", fontsize=9.7)
    fig.text(
        0.545,
        0.025,
        "Time within the cycle (daisy lifetimes)",
        ha="center",
        fontsize=9.7,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, ls=ls, lw=1.65, label=label)
            for (c, ls), label in zip(
                STYLES, ["Shared climate", "Isolated daisies"], strict=True
            )
        ]
        + [Line2D([], [], **refstyle, label="At 295.5 K")],
        loc="upper center",
        bbox_to_anchor=(0.534, 1.012),
        ncol=3,
        fontsize=9.3,
        frameon=False,
        handlelength=2.1,
        handletextpad=0.5,
        columnspacing=1.1,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths",
        type=Path,
        help="Compute the phase averages from simulated histories.",
    )
    parser.add_argument(
        "--timing",
        type=Path,
        help="Override the timing measurements in the data directory.",
    )
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, help="Directory for the printed plot.")
    opt = parser.parse_args()
    file = opt.data / "cycle_phase.csv"
    if opt.paths:
        collect(opt.paths).to_csv(file, index=False, mode="x", float_format="%.14g")
    df = pd.read_csv(file)
    validate(df, pd.read_csv(opt.timing or opt.data / "timing.csv"))
    if opt.out:
        opt.out.mkdir(exist_ok=True, parents=True)
        fig = draw(df)
        fig.savefig(
            opt.out / "response_cycle.pdf",
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)
