"""Show the evolution of mutation size and its association with shade in two populations."""
from argparse import ArgumentParser
import os
from pathlib import Path
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D

from confirm_hybrid import SHADE_EDGES as SHADE, SIGNALS, FRESH
from split_course import CASES, DATES, EDGES, HERE, LIFE, N, adults, check, four_detail, p

INK, SLATE, LINE = "#102E43", "#405D70", "#BDC9D1"
TEAL, RUST = "#006863", "#AF481D"
COLORS = LinearSegmentedColormap.from_list(
    "population", ["#FFFFFF", "#D1EBE5", "#80C5BB", "#208C84", "#00524F", "#102E43"]
)
TIME = np.arange(p.STEPS // LIFE + 1)
CUT = four_detail.CUT
LABELS = ("Fast 25%, slow 25%", "Fast 40%, slow 11%")
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.6, "axes.labelcolor": INK,
    "xtick.labelsize": 9.1, "ytick.labelsize": 9.1, "text.color": INK,
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.edgecolor": SLATE,
    "axes.linewidth": .55, "axes.spines.right": False, "axes.spines.top": False,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2,
    "ytick.major.pad": 2, "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def joint(a, m):
    # A float32 copy of the largest allowed m rounds just above 0.2.
    cells = np.histogram2d(a, np.clip(m, p.LOW, p.HIGH), bins=(SHADE, EDGES))[0].T
    assert cells.sum() == N
    return cells * 100 / N


def conditional(a, m):
    for group in (m <= CUT, m > CUT):
        assert group.any()
        counts = np.histogram(a[group], SHADE)[0]
        assert counts.sum() == group.sum()
        yield counts * 100 / group.sum()


def size_axis(ax, visible):
    ax.set_ylim(np.log10(EDGES[[0, -1]]))
    ax.set_yticks(np.log10([.001, .01, .1, .2]), ["0.001", "0.01", "0.1", "0.2"])
    if visible:
        ax.set_ylabel("Mutation size $m$", labelpad=3)
    else:
        ax.tick_params(left=False, labelleft=False)


def scale(fig, rect, stream, ticks, title):
    cb = fig.colorbar(stream, cax=fig.add_axes(rect), ticks=ticks)
    cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    cb.outline.set_edgecolor(LINE)
    cb.ax.tick_params(length=2.1, pad=2)
    cb.set_label(title, labelpad=3)


def chart():
    path = HERE / "split_course.npz"
    check(path)
    fig = plt.figure(figsize=(6.55, 7.24))
    left, right, gap = .117, .866, .024
    half = (right - left - 2*gap) / 2
    width = (right - left - 3*gap) / 4
    def title(x, y, letter, label):
        fig.text(x, y, letter, fontsize=11.4, va="center", weight="bold")
        fig.text(x+.037, y, label, fontsize=9.8, va="center", weight="bold")

    with np.load(path, allow_pickle=False) as archive:
        for i, key in enumerate(CASES):
            x = left + i * (half + 2 * gap)
            title(x, .969, "AB"[i], LABELS[i])
            ax = fig.add_axes([x, .766, half-.086, .17])
            course = archive[key].astype(float) * 100 / N
            field = ax.pcolormesh(TIME, np.log10(EDGES), course.T, cmap=COLORS,
                                  norm=PowerNorm(1/3, vmin=0, vmax=100), rasterized=True)
            ax.axvline(p.RISE / LIFE, c=SLATE, ls=(0, (3, 2)), lw=.85)
            ax.set(xticks=[0, 360, 1200], xlim=(0, 1200))
            size_axis(ax, not i)
            end = fig.add_axes([x+half-.065, .766, .065, .17])
            sample = course[-180:].mean(axis=0)
            assert np.isclose(sample.sum(), 100) and sample.max() < 25
            end.stairs(sample, np.log10(EDGES), orientation="horizontal",
                       color=INK, lw=.9, fill=True, facecolor="#8BB3C6")
            size_axis(end, False)
            end.set(xlim=(0,25), xticks=[25], xticklabels=["25%"])
            end.spines["left"].set_visible(False)
    fig.text((left+right)/2, .711, "Time from gray founders (daisy lifetimes)", ha="center")
    scale(fig, [.888, .766, .014, .17], field, [0, 1, 5, 20, 50, 100], "Daisies per bin (%)")
    fig.add_artist(Line2D([.015, .985], [.684, .684], lw=.6, color=LINE, transform=fig.transFigure))
    for k, (color, label) in enumerate(((TEAL, r"Small mutation size ($m\leq 0.02$)"),
                                         (RUST, r"Large mutation size ($m>0.02$)"))):
        x = .067 + k*.468
        fig.add_artist(Line2D([x, x+.043], [.657]*2, color=color, lw=1.6, transform=fig.transFigure))
        fig.text(x+.055, .657, label, va="center", color=color, fontsize=9.6)
    for i, (base, mark) in enumerate(((.389, "C"), (.071, "D"))):
        title(.021, base+.22, mark, ("Population A in the final 20-lifetime cycle", "Population B in the final 20-lifetime cycle")[i])
        for j, ((a, m), t) in enumerate(zip(adults(i), DATES, strict=True)):
            x = left + j*(width+gap)
            ax = fig.add_axes([x, base, width, .147])
            hist = fig.add_axes([x, base+.155, width, .04])
            for values, color in zip(conditional(a,m), (TEAL, RUST), strict=True):
                assert values.max() <= 30
                hist.stairs(values, SHADE, color=color, lw=1.1 if color == TEAL else .9)
            hist.set(xlim=(0, 1), ylim=(0, 30), xticks=[])
            hist.set_yticks([30], ["30%"])
            if j:
                hist.tick_params(left=False, labelleft=False)
                hist.spines["left"].set_visible(False)
            h = joint(a,m)
            assert h.max() <= 3
            layer = ax.pcolormesh(SHADE, np.log10(EDGES), h, cmap=COLORS,
                                  norm=PowerNorm(.4, vmin=0, vmax=3), rasterized=True)
            ax.axhline(np.log10(CUT), c=SLATE, ls=(0, (3, 2)), lw=.8)
            size_axis(ax, not j)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
            if not i:
                ax.tick_params(bottom=False, labelbottom=False)
                name = ("Rising", "Peak", "Falling", "Trough")[j]
                fig.text(x+width/2, .343, f"{name} ({t//LIFE:,})", ha="center",
                         va="center", fontsize=9.1, color=SLATE)
        scale(fig, [.888, base, .014, .147], layer, [0, .25, 1, 2, 3], "Daisies per cell (%)")
    fig.text((left+right)/2, .014, "Individual albedo $a$", ha="center")
    return fig


def profiles():
    """Distributions in each of the 24 fresh repetitions at withdrawal."""
    fig = plt.figure(figsize=(6.55, 2.89))
    with np.load(HERE / "final_profiles.npz", allow_pickle=False) as archive:
        waves, seeds = archive["waves"], archive["seeds"]
        assert list(zip(seeds, waves, strict=True)) == [(i, s) for i in FRESH for s in SIGNALS]
        for j, (wave, label) in enumerate(zip(SIGNALS, ("Fast and slow", "Slow only", "Slow only"), strict=True)):
            x = .113 + .308*j
            w = .242
            fig.text(x-.012, .94, "ABC"[j], weight="bold", fontsize=11, va="center")
            fig.text(x + w/2, .94, label, fontsize=9.9, weight="bold", ha="center", va="center")
            fig.text(x + w/2, .851, ("25% each", "35.4%", "50%")[j], color=SLATE,
                     fontsize=9.3, va="center", ha="center")
            for title, y, edges, ticks, color in (("sizes", .571, EDGES, [0,20,40], TEAL),
                                                   ("shades", .166, SHADE, [0,12,24], "#245487")):
                ax = fig.add_axes([x, y, w, .235])
                n = archive[title][waves == wave]
                assert n.shape == (len(FRESH), len(edges)-1)
                assert np.all(n >= 0) and np.all(n.sum(axis=1) == N)
                percent = 100.0 * n / N
                vertical = ticks[-1] * 1.10
                assert percent.max() < vertical
                ax.set_ylim(0, vertical)
                ax.set_yticks(ticks)
                if j:
                    ax.tick_params(labelleft=False)
                for k in ticks[1:]:
                    ax.axhline(k, color="#DCE6EA", lw=.6)
                if title == "sizes":
                    ax.set_xscale("log")
                    ax.set_xticks([.001, .01, .2], ["0.001", "0.01", "0.2"])
                    ax.tick_params(axis="x", pad=5)
                    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
                else:
                    ax.set_xticks([0., .5, 1.], ["0", "0.5", "1"])
                ax.set_xlim(edges[0], edges[-1])
                for row in percent:
                    ax.stairs(row, edges, color=color, alpha=.19, lw=.58, baseline=None)
                ax.stairs(percent.mean(axis=0), edges, color=color, lw=1.48, baseline=None)
    fig.text(.017, .492, "Daisies per bin (%)", rotation=90, ha="center", va="center")
    fig.text(.551, .439, "Mutation size $m$ (log scale)", ha="center", va="center")
    fig.text(.551, .037, "Individual albedo $a$", ha="center", va="center")
    return fig


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    for name, make in (("mutation_shade", chart), ("mutation_profiles", profiles)):
        fig = make()
        fig.savefig(opt.out / f"{name}.pdf", dpi=360,
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
