"""Plot phase profiles and all 100 pairs under a smooth irradiance cycle."""
from pathlib import Path
import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NAVY, SEA, RUST, GRAY = "#102E43", "#006E69", "#A63B15", "#435F72"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 9.3, "ytick.labelsize": 9.3, "legend.fontsize": 9.4,
    "axes.edgecolor": GRAY, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": .65,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "legend.frameon": False, "lines.solid_capstyle": "round", "pdf.fonttype": 42,
    "savefig.facecolor": "white"})


def draw(data, out, check):
    x = np.genfromtxt(data/"phase.csv", names=True, delimiter=",")
    events = pd.read_csv(data/"histories.csv").query("series=='sine'")
    spread = pd.read_csv(data/"sensitivity.csv")
    points = spread.merge(events, on=["signal", "seed"], validate="1:1")
    assert len(points) == 200 and points.strict.eq(1).all()
    assert points.fixed_rms.nunique() == 1
    np.testing.assert_array_equal(x["update"], np.arange(30))
    np.testing.assert_allclose(x["light"], 1.26 + .36*np.sin(2*np.pi*x["update"]/30))
    # Phase zero is shown again at the end of one cycle.
    phase = np.arange(31) % 30
    time = np.arange(31) / 10
    gray = 1 - 295.5**4 * 5.67e-8 / (917. * 1.26)
    fig = plt.figure(figsize=(6.45, 2.68))
    for j, field in enumerate(("albedo", "temperature")):
        ax = fig.add_axes([.063 + .356*j, .30, .245, .475])
        ax.set_title(("A   Mean albedo", "B   Temperature (K)")[j],
                     loc="left", fontsize=10.4, color=NAVY, weight="bold", pad=23)
        ax.axvline(1.5, color="#B5C4CB", lw=.9, zorder=-1)
        for h, name in enumerate(("Brighter", "Dimmer")):
            ax.text(.25 + .5*h, 1.035, name, transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=9.3, color=GRAY)
        for arm, color, label, style in (
                ("thermal", SEA, "Thermal feedback", "-"),
                ("separate", RUST, "No thermal feedback", (0, (4, 2)))):
            key = arm + "_" + field + "_"
            lo, mid, hi = [x[key + q][phase] for q in ("10", "50", "90")]
            assert np.all((lo <= mid) & (mid <= hi))
            ax.fill_between(time, lo, hi, color=color, alpha=.17, lw=0, zorder=1)
            ax.plot(time, mid, color=color, lw=1.7, ls=style, label=label, zorder=3)
        fixed = x["gray"][phase] if j else np.full(time.shape, gray)
        ax.plot(time, fixed, color=GRAY, lw=1.35, ls=(0, (1.4, 1.6)),
                label="Fixed gray surface", zorder=2)
        ax.set(xlim=(0, 3), xticks=[0, 1.5, 3], xticklabels=["0", "1.5", "3"])
        if j:
            ax.set(ylim=(248, 352), yticks=[250, 275, 295.5, 320, 350],
                   yticklabels=["250", "275", "295.5", "320", "350"])
            ax.axhline(295.5, color="#BECBD0", lw=.8, zorder=0)
        else:
            ax.set(ylim=(.3, .8), yticks=[.3, .4, .5, .6, .7, .8])
        ax.tick_params(pad=2, length=2.7)
    fig.text(.361, .135, "Time within a cycle (daisy lifetimes)", ha="center")
    handles, labels = ax.get_legend_handles_labels()
    ax = fig.add_axes([.752, .30, .228, .475])
    ax.set_title("C   Error (K)", loc="left", fontsize=10.4, weight="bold", color=NAVY, pad=23)
    ax.text(.5, 1.035, "100 pairs", transform=ax.transAxes,
            va="bottom", ha="center", color=GRAY, fontsize=9.3)
    for arm, color, shape in (("thermal", SEA, "o"), ("separate", RUST, "s")):
        v = points[points.signal == arm]
        assert len(v) == 100
        ax.scatter(v.median_sd, v.rms, c=color, marker=shape, s=6, lw=0, alpha=.44)
    ax.axhline(points.fixed_rms.iat[0], color=GRAY, lw=1.35, ls=(0, (1.4, 1.6)))
    ax.set(xlim=(.13, .37), xticks=[.15, .25, .35],
           ylim=(9, 32), yticks=[10, 15.2, 20, 25, 30], yticklabels=["10","15.2","20","25","30"])
    ax.tick_params(pad=2, length=2.7)
    fig.text(.866, .135, "Spread of shades", ha="center")
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.005),
               columnspacing=1.5, handlelength=2.1, handletextpad=.6, borderaxespad=0)
    fig.canvas.draw()
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "temperature.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(check=None)
    args = parser.parse_args()
    draw(args.data, args.out, args.check)
