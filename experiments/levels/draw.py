"""Draw the measurements used in the two irradiance-level figures."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from excursions import HERE, STEPS, LAST, N, schedule, sw

DATA = HERE / "data"
NAVY, TEAL, SIENNA, GRAY = "#102E43", "#006E69", "#A63B15", "#435F72"
LINE = "#D2DFE6"
CM = LinearSegmentedColormap.from_list(
    "albedo", ["#FAFBFC", "#B6E3DD", "#58B9AE", "#086F70", "#164460", "#101A33"])
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.4, "axes.labelsize": 9.4,
    "xtick.labelsize": 9.2, "ytick.labelsize": 9.2, "legend.fontsize": 9.4,
    "axes.edgecolor": GRAY, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": .65,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "legend.frameon": False, "lines.solid_capstyle": "round", "pdf.fonttype": 42,
    "savefig.facecolor": "white", "mathtext.fontset": "dejavusans"})


def finish(fig, target, args):
    fig.canvas.draw()
    fig.savefig(args.out / (target + ".pdf"), dpi=450,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def gallery(args):
    # The first preassigned seed for each level count. No selection by outcome.
    runs = pd.read_csv(args.data / "confirm.csv")
    samples = runs.query("move == 2 and hold == 3 and spread == 1.54 and seed == 1001")
    assert list(samples.levels) == [2, 3, 4, 5]
    fig = plt.figure(figsize=(6.45, 2.73))
    width, length = .183, 120
    with np.load(args.data / "confirm-1.npz") as file:
        for i, row in enumerate(samples.itertuples()):
            x = .101 + .208 * i
            light, _ = schedule(row.levels, row.move, row.hold, row.spread, row.seed)
            hist = file[f"{row.Index}_hist"][-length:]
            assert (hist.sum(1) == N).all()
            hi = fig.add_axes([x, .680, width, .205])
            hi.plot((np.arange(length) + .5) / 10, light[-length:] / sw.L0,
                    color=NAVY, lw=.87)
            hi.set(xlim=(0, 12), ylim=(.76, 1.29), xticks=[], yticks=[.8, 1, 1.2])
            hi.set_title(f"{'ABCD'[i]}   {row.levels} levels", loc="left", fontsize=10,
                         weight="bold", color=NAVY, pad=5)
            hi.tick_params(length=2.3, pad=2)
            ax = fig.add_axes([x, .274, width, .351])
            share = (100. / N) * hist.T
            assert np.allclose(share.sum(0), 100.) and share.max() < 25
            im = ax.imshow(share, extent=(0, 12, 0, 1), origin="lower",
                           interpolation="nearest", aspect="auto", cmap=CM,
                           norm=PowerNorm(.5, vmin=0, vmax=25))
            ax.set(xticks=[0, 6, 12], yticks=[0, .5, 1], yticklabels=["0", ".5", "1"])
            ax.tick_params(length=2.3, pad=2)
            if i == 0:
                hi.set_ylabel("$L/L_0$", labelpad=3)
                ax.set_ylabel("Albedo", labelpad=4)
            else:
                for a in (hi, ax):
                    a.tick_params(axis="y", labelleft=False)
    fig.text(.506, .123, "Time (daisy lifetimes)", ha="center",
             va="center")
    cax = fig.add_axes([.927, .274, .015, .611])
    bar = fig.colorbar(im, cax=cax, ticks=[0, 1, 4, 9, 16, 25])
    bar.ax.tick_params(length=2, pad=2)
    bar.outline.set_linewidth(.5)
    fig.text(.51, .044, "Color gives the percentage of daisies in each albedo bin.",
             ha="center", va="center", color=GRAY)
    finish(fig, "levels", args)


def arrivals(args):
    """Use a fixed set of middle visits for both responses and their recent history."""
    records = pd.read_csv(args.data / "parents.csv.gz", float_precision="round_trip")
    records = records.query("level == 1 and previous != 1 and reading == 1")
    runs = pd.read_csv(args.data / "confirm.csv")
    indices = runs.query("levels == 3 and move == 2 and hold == 3 and spread == 1.54")
    positions = np.arange(-3, 3)
    traces = {0: [], 2: []}
    prior = pd.read_csv(args.data / "preceding.csv", float_precision="round_trip").set_index("seed")
    with np.load(args.data / "confirm-1.npz") as file:
        for row in indices.itertuples():
            light, _ = schedule(3, 2, 3, 1.54, row.seed)
            A = np.r_[prior.loc[row.seed].to_numpy(), file[str(row.Index) + "_mean"]]
            for previous, sub in records[records.seed == row.seed].groupby("previous"):
                t = sub.t.to_numpy()[:, None] + positions
                reflectivity = A[t - (STEPS - LAST) + 3]
                flux = light[t]
                T = (sw.S * flux * (1 - reflectivity) / sw.SIG)**.25
                assert np.allclose(T[:, 3], sub.temperature) and np.allclose(reflectivity[:, 3], sub.albedo)
                assert np.all(flux[:, 3:] == sw.L0)
                traces[previous].append(np.stack([flux / sw.L0, reflectivity, T], axis=1))
    assert [len(np.concatenate(traces[p])) for p in (0, 2)] == [2051, 2060]
    fig = plt.figure(figsize=(6.45, 2.56))
    labels = ["Irradiance, $L/L_0$", "Mean albedo", "Temperature (K)"]
    bounds = [(.754, 1.29), (.508, .73), (278, 313)]
    yticks = [[.8, 1, 1.2], [.55, .60, .65, .70], [280, 290, 300, 310]]
    for i, title in enumerate(labels):
        ax = fig.add_axes([.079 + .328 * i, .287, .244, .558])
        ax.set_title(f"{'ABC'[i]}   {title}", fontsize=9.7, color=NAVY, loc="left",
                     weight="bold", pad=6)
        ax.axvspan(-.05, 2.15, color="#E6F1F4", zorder=-3, ec="none")
        ax.set(xlim=(-3.15, 2.15), ylim=bounds[i], xticks=positions, yticks=yticks[i])
        ax.tick_params(length=2.5, pad=2)
        if i == 2:
            ax.axhline(sw.TOPT, linewidth=1.05, color=GRAY, ls=(0, (3, 2)), zorder=-1)
        for previous, color, marker, name in [(0, SIENNA, "o", "After dim light"),
                                               (2, TEAL, "s", "After bright light")]:
            x = np.concatenate(traces[previous])[:, i]
            to = 4 if i == 0 else 6
            ax.plot(positions[:to], x.mean(0)[:to], lw=1.6, marker=marker, markersize=4.2,
                    markeredgewidth=.4, markeredgecolor="white", color=color, label=name)
            if i == 0:
                print("Plotted visits", previous, len(x))
        if i == 0:
            ax.plot([0, 1, 2], [1., 1., 1.], color=NAVY, lw=1.6, marker="o",
                    markersize=4.2, markeredgecolor="white", markeredgewidth=.4)
    fig.text(.508, .128, "Updates relative to arrival at the middle light level", ha="center")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(.50, -.013),
               borderaxespad=0, handlelength=2, handletextpad=.6, columnspacing=3.0)
    finish(fig, "returns", args)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(check=None)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    gallery(options)
    arrivals(options)
