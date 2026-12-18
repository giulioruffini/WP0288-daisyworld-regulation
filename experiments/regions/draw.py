"""Draw the regional shade distributions and the paired placement tests."""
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
from matplotlib.lines import Line2D

from planet import sw

HERE = Path(__file__).resolve().parent
INK, TEAL, SIENNA, SLATE = "#102E43", "#006E69", "#A63B15", "#435F72"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.8,
    "xtick.labelsize": 9.2, "ytick.labelsize": 9.2,
    "axes.edgecolor": SLATE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.linewidth": .65,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.facecolor": "white"})


def draw_organization(args):
    """Compare two measures of variance in the same paired light tests."""
    d = pd.read_csv(args.organization)
    before, after = [d.loc[d.stage == name].set_index("seed").sort_index()
                     for name in ("steady", "mixed")]
    assert len(before) == 70 and before.index.equals(after.index)
    np.testing.assert_allclose(before.variance, after.variance, rtol=0, atol=1e-14)
    assert (after.two < before.two).all()
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(6.15, 2.92))
    fig.subplots_adjust(left=.108, right=.985, bottom=.197, top=.740, wspace=.115)
    for ax, col, title in zip(axes, ("variance", "within"),
                              ("A   Whole planet", "B   Within regions")):
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=6)
        ax.plot(np.vstack([before[col], after[col]]), np.vstack([before.two, after.two]),
                color="#BACAD1", lw=.48, zorder=1)
        for group, marker, color, label in [
                (before, "s", SIENNA, "Original locations"),
                (after, "o", TEAL, "After mixing")]:
            ax.scatter(group[col], group.two, s=12, c=color, marker=marker,
                       lw=.28, edgecolors="white", zorder=3, label=label)
        ax.set(xlim=(-.003, .178), ylim=(0, 10), xticks=[0, .04, .08, .12, .16],
               xticklabels=["0", "0.04", "0.08", "0.12", "0.16"], yticks=range(0, 11, 2))
        ax.tick_params(pad=2, length=2)
        ax.grid(axis="y", color="#E1EBEF", lw=.5)
    axes[0].set_ylabel("Error after two updates (K)")
    fig.text(.546, .032, "Variance of individual albedo", ha="center", va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.54, 1.012),
               ncol=2, frameon=False, handletextpad=.1, markerscale=1.6, columnspacing=2.2)
    fig.canvas.draw()
    fig.savefig(args.out / "organization.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main(args):
    h = pd.read_csv(args.data / "profiles.csv")
    p = pd.read_csv(args.data / "placement.csv").query('climate == "shared" and seed == 323')
    assert set(h.seed) == set(p.seed) == {323}
    fig = plt.figure(figsize=(6.15, 3.6))
    states = [("cycles", 0, "A   After 46 cycles"),
              ("steady", 0, "B   Steady light"),
              ("steady", 1, "C   After mixing")]
    rows = [("planet", INK, 8000), ("west", TEAL, 5000), ("east", SIENNA, 3000)]
    hist = {}
    for j, (date, moved, title) in enumerate(states):
        x, width = .188 + j * .274, .238
        col = h.loc[(h.date == date) & (h.moved == moved)]
        trial = p.loc[(p.date == date) & (p.moved == moved)].iloc[0]
        fig.text(x + width / 2, .953, title, ha="center", va="center", weight="bold")
        for i, (name, color, size) in enumerate(rows):
            y = .691 - i * .224
            frame = col.loc[col.region == name].sort_values("bin")
            count = frame["count"].to_numpy()
            assert len(count) == 50 and count.sum() == size
            hist[i, j] = count
            share = 100 * count / size
            assert share.max() < 22
            ax = fig.add_axes([x, y, width, .182])
            ax.stairs(share, np.linspace(0, 1, 51), fill=True, lw=0, color=color)
            ax.axvline(sw.OPT, lw=.9, ls=(0, (3, 2)), color=SLATE)
            ax.set(xlim=(0, 1), ylim=(0, 22), xticks=[0, .5, 1],
                   xticklabels=["0", "0.5", "1"], yticks=[0, 20], yticklabels=["0", "20%"])
            ax.tick_params(pad=2, length=2, labelleft=j == 0, labelbottom=i == 2, bottom=i == 2)
            ax.axhline(20, lw=.45, zorder=-1, color="#CDDBE2")
            if j == 0:
                fig.text(.012, y + .09, name.capitalize(), ha="left", va="center",
                         color=color, weight="bold")
        fig.text(x + width / 2, .055, f"{trial.two:.1f} K", ha="center",
                 va="center", weight="bold", fontsize=10.6)
    assert np.array_equal(hist[0, 1], hist[0, 2])
    for j in range(3):
        assert np.array_equal(hist[0, j], hist[1, j] + hist[2, j])
    fig.text(.58, .131, "Individual albedo", ha="center", va="center")
    fig.add_artist(Line2D([.012, .978], [.1, .1], transform=fig.transFigure,
                          color="#B5C9D1", lw=.65))
    fig.text(.012, .055, "Error after two updates", ha="left", va="center", fontsize=9.0)
    fig.canvas.draw()
    args.out.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out / "regions.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    draw_organization(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--organization", type=Path, default=HERE / "organization.csv")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.set_defaults(check=None)
    main(parser.parse_args())
