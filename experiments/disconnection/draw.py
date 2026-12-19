"""Distributions of individual albedo at a common age, with phases kept separate."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from climate import GRAY, N, HERE, NSEED
from extend import BINS, ORDER, DURATION, NEUTRAL

INK = "#14324a"
DIM = "#0e6094"
BRIGHT = "#bb451a"
STEADY = "#45616e"
TICK = "#405764"
AXIS = "#9aadb8"
GRID = "#d8e3e8"
DASH = (0, (3, 1.7))
NAMES = [
    "Shared\nclimate",
    "Isolated\ndaisies",
    "Shared,\nfixed offset",
    "Gray,\nfixed offset",
    "Same\nsite",
    "Random\nparent",
]
HEAD = ["Steady light", "12% step", "100 lifetimes", "4 lifetimes"]
CELLS = [
    [("constant", "all", STEADY)],
    [("down", "all", DIM), ("up", "all", BRIGHT)],
    [("slow", "min", DIM), ("slow", "max", BRIGHT)],
    [("fast", "min", DIM), ("fast", "max", BRIGHT)],
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.62,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": TICK,
        "ytick.color": TICK,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 8.9,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)


def profiles(data, last=False):
    df = pd.read_csv(data / ("last.csv" if last else "counts.csv"))
    if last:
        df["samples"] = 1
        df["phase"] = df.phase.replace({"end": "all"})
    recent = df[df.end == NEUTRAL]
    df = df[df.end == DURATION]
    f, axis = plt.subplots(6, 4, figsize=(6.3, 5.48))
    f.subplots_adjust(
        left=0.215, right=0.98, top=0.863, bottom=0.102, wspace=0.178, hspace=0.285
    )
    later = "#75408f"
    longdash = (0, (4, 1.3, 1, 1.3))
    labels = [
        (STEADY, "-", "Steady"),
        (DIM, "-", "Dim or minimum"),
        (BRIGHT, DASH, "Bright or maximum"),
        (later, longdash, "Later in E and F"),
    ]
    handles = [Line2D([], [], c=c, ls=s, lw=1.6, label=t) for c, s, t in labels]
    f.legend(
        handles=handles,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.515, 1.0),
        handlelength=1.95,
        handletextpad=0.45,
        columnspacing=1.2,
        frameon=False,
        borderaxespad=0.0,
        fontsize=9.0,
    )
    edges = np.linspace(0, 1, BINS + 1)
    ticks = [f"b{k:02}" for k in range(BINS)]
    for i, rule in enumerate(ORDER):
        for j, cells in enumerate(CELLS):
            ax = axis[i, j]
            vmax = [20, 40, 20, 60, 4, 4][i]
            ax.set_xlim(-0.015, 1.015)
            ax.set_ylim(-0.024 * vmax, 1.04 * vmax)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.axvline(GRAY, c="#7a8d98", ls=(0, (1.2, 1.8)), lw=0.83, zorder=1)
            for history, phase, color in cells:
                g = df[(df.arm == rule) & (df.light == history) & (df.phase == phase)]
                assert g.seed.nunique() == len(g) == NSEED
                h = (g[ticks].values / (N * g.samples.values[:, None])).mean(0) * 100
                assert h.max() < vmax and abs(h.sum() - 100.0) < 1.0e-10
                ax.stairs(h, edges, fill=True, color=color, alpha=0.125, lw=0)
                ax.stairs(
                    h,
                    edges,
                    color=color,
                    lw=1.12,
                    ls=DASH if color == BRIGHT else "-",
                    baseline=None,
                )
            if i >= 4 and j == 0:
                late = recent[(recent.arm == rule) & (recent.light == "constant")]
                assert late.seed.nunique() == len(late) == NSEED
                h = (late[ticks].values / (N * late.samples.values[:, None])).mean(
                    0
                ) * 100
                assert h.max() < vmax and abs(h.sum() - 100.0) < 1.0e-10
                ax.stairs(h, edges, baseline=None, color=later, ls=longdash, lw=1.38)
            ax.set_yticks([0, vmax // 2, vmax])
            ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
            ax.tick_params(
                pad=1.9,
                labelbottom=(i == 5),
                labelleft=(j == 0),
                left=(j == 0),
                bottom=(i == 5),
            )
            if i == 0:
                ax.set_title(HEAD[j], pad=5)
            if j == 0:
                pos = ax.get_position()
                y = (pos.y0 + pos.y1) / 2.0
                f.text(
                    0.013,
                    y,
                    chr(65 + i),
                    weight="bold",
                    ha="left",
                    va="center",
                    fontsize=9.6,
                )
                f.text(0.149, y, NAMES[i], ha="right", va="center", fontsize=8.85)
    f.text(0.597, 0.007, "Individual albedo", ha="center", va="bottom", fontsize=9.2)
    f.text(
        0.012,
        0.930,
        "Daisies per bin (%)",
        ha="left",
        va="center",
        fontsize=9.0,
        weight="bold",
    )
    f.text(
        0.799,
        0.930,
        "Cycle period",
        ha="center",
        va="center",
        fontsize=9.0,
        weight="bold",
    )
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--last",
        action="store_true",
        help="Draw the terminal censuses and extremes of the last cycle, in place of interval means.",
    )
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    fig = profiles(opt.data, opt.last)
    fig.savefig(
        opt.out / ("final_census.pdf" if opt.last else "disconnection.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
