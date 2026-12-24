"""Draw Figure 6 and Figure S21 from the supplied observations.

python3 figures.py --out DIR
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial"], "pdf.fonttype": 42, "mathtext.fontset": "stixsans"}
INK, GREEN, BLUE, SUN, RED, GREY = "#222222", "#00795A", "#0A5A8F", "#B5700A", "#B23A48", "#6E6E6E"
LINES = {"both": ("Both interactions", "#0072B2", "-"), "gray births": ("Births follow a gray planet", "#D55E00", "-"),
         "no competition": ("No competition", "#009E73", "-"), "one shade": ("One fixed shade", "#6E6E6E", (0, (4, 1.5)))}


def save(figure, path):
    figure.savefig(path, metadata={"CreationDate": None})
    plt.close(figure)


def healthy_life(out):
    """Figure S21. Healthy life over time and the gain over gray daisies."""
    plt.rcParams.update({**STYLE, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7})
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw=dict(width_ratios=(1, 1, 1.12)))
    course = pd.read_csv(HERE / "data" / "cycles.csv").groupby(["tau", "rule", "cycle"]).health.mean()
    for a, tau, title in zip(axes, (20, 10), ("Two lifetimes without growth", "One lifetime")):
        for rule, (label, color, style) in LINES.items():
            health = course[tau, rule]
            a.plot((health.index - .5) * 3, health, color=color, ls=style, lw=1.4, label=label)
        a.axvline(84, color="#999999", lw=.7, ls=":")
        a.set(xlim=(0, 360), ylim=(0, 1.02), xticks=(0, 120, 240, 360), xlabel="Time (daisy lifetimes)")
        a.set_title(title, fontsize=8, loc="left", pad=5)
    axes[0].set_ylabel("Health per site")
    axes[1].set_yticklabels([])
    axes[0].legend(frameon=True, framealpha=1, edgecolor="none", fontsize=7, loc="lower left", handlelength=2, borderpad=0, labelspacing=.3)

    cells = pd.read_csv(HERE / "data" / "periods.csv").groupby(["tau", "period", "rule"])
    score, alive = cells.P.mean().unstack(), cells.alive.sum().unstack()
    gain = (score["both"] - score["one shade"]).unstack()
    dead = (alive["both"] + alive["one shade"] == 0).unstack()
    a = axes[2]
    colors = LinearSegmentedColormap.from_list("gain", ("#B8420A", "#F4C9AE", "#F7F7F7", "#A9CCE3", "#0A5A8F"))
    a.imshow(gain.values, origin="lower", aspect="auto", cmap=colors, norm=TwoSlopeNorm(0, -.4, .4))
    for i, j in np.ndindex(gain.shape):
        value = gain.values[i, j]
        if dead.values[i, j]:
            a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#3A3A3A", lw=0))
        else:
            a.text(j, i, f"{value:+.2f}".replace("-", "\u2212").replace("0.", "."), ha="center", va="center",
                   fontsize=6.6, color="white" if abs(value) > .28 else INK)
    a.set(xticks=range(gain.shape[1]), yticks=range(gain.shape[0]), xlabel="Length of a light cycle (lifetimes)",
          ylabel="Endurance without growth (lifetimes)")
    a.set_xticklabels([f"{v / 10:g}" for v in gain.columns])
    a.set_yticklabels([f"{v / 10:g}" for v in gain.index])
    a.spines[:].set_visible(False)
    a.tick_params(length=0)
    a.set_title("Gain over gray daisies", fontsize=8, loc="left", pad=5)
    for i, a in enumerate(axes):
        a.text(-.02 if i else -.17, 1.09, "ABC"[i], transform=a.transAxes, fontsize=9.5, fontweight="bold",
               ha="right" if i else "left", va="bottom")
    figure.subplots_adjust(left=.065, right=.995, bottom=.17, top=.87, wspace=.17)
    p = axes[2].get_position()
    axes[2].set_position([p.x0 + .055, p.y0, p.width - .055, p.height])
    save(figure, out / "healthy_life.pdf")


def machine(out):
    """Figure 6. The living daisies, the climate they share, the star, chance and the score."""
    plt.rcParams.update({**STYLE, "font.size": 7.5})
    figure, a = plt.subplots(figsize=(5.25, 3.45))
    figure.subplots_adjust(0, 0, 1, 1)
    a.set(xlim=(0, 105), ylim=(0, 69))
    a.axis("off")
    dashed = (0, (3, 2))

    def box(x, y, width, height, edge, fill, style="-", line=1.):
        a.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=1.4", ec=edge, fc=fill, lw=line, ls=style))

    def text(x, y, words, color=INK, size=7.5, **options):
        a.text(x, y, words, color=color, fontsize=size, ha=options.pop("ha", "center"), va="center", linespacing=1.35, **options)

    def arrow(start, end, color, style="-", line=1.2):
        a.annotate("", end, start, arrowprops=dict(arrowstyle="-|>,head_width=.17,head_length=.34", color=color, lw=line, ls=style, shrinkA=0, shrinkB=0))

    box(29, 21, 46, 46, GREEN, "#F3FAF7", (0, (4, 2)), 1.1)
    text(52, 64, "GAIA, the machine that persists", GREEN, 8, fontweight="bold")
    box(32, 46, 40, 14.5, GREEN, "#DDF0E8")
    text(52, 56.6, "Living daisies", fontweight="bold")
    text(52, 50.9, "number, shades $a_i$, health $h_i$\nbirth, competition, death")
    box(32, 24, 40, 12.5, BLUE, "#E2EEF7")
    text(52, 33, "Climate", fontweight="bold")
    text(52, 28, "albedo $A_t$, temperature $T_t$")
    arrow((41, 46), (41, 36.5), GREEN)
    text(39.8, 41.2, "shades set\nthe albedo", GREEN, 7, ha="right")
    arrow((60, 36.5), (60, 46), BLUE)
    text(61.2, 41.2, "temperature\nsets growth", BLUE, 7, ha="left")
    box(.6, 23.5, 21, 13.5, SUN, "#FFF4E0")
    text(11.1, 33, "Star", fontweight="bold")
    text(11.1, 28, "light $SL_t$")
    arrow((21.6, 30.2), (32, 30.2), SUN)
    box(.6, 46.5, 21, 13.5, GREY, "#F4F4F4", dashed)
    text(11.1, 56, "Chance", fontweight="bold")
    text(11.1, 51, "births, deaths,\nmutations")
    arrow((21.6, 53.2), (32, 53.2), GREY, dashed, 1.)
    box(83, 37.5, 21.4, 13, SUN, "#FFF4E0")
    text(93.7, 46.8, "Reflected light", fontweight="bold")
    text(93.7, 41.6, "$SL_tA_t$")
    arrow((72, 33), (83, 42), SUN)
    box(83, 19.5, 21.4, 13, RED, "#FBE9EA")
    text(93.7, 28.8, "Infrared", fontweight="bold")
    text(93.7, 23.6, r"$\sigma T_t^4$")
    arrow((72, 28), (83, 26), RED)
    box(29, 1, 46, 12.5, INK, "white")
    text(52, 10, "Persistence score $P_H$", fontweight="bold")
    text(52, 5, "living daisies weighted by their health,\naveraged over time")
    arrow((52, 21), (52, 13.5), GREY, dashed, 1.)
    text(53.4, 17.3, "record", GREY, 7, ha="left")
    save(figure, out / "machine.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    healthy_life(args.out)
    machine(args.out)
