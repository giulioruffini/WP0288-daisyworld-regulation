"""Draw Figures 1–5 from the supplied data without running simulations.

Use --only to select individual panels or figures.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wp0288-mpl"))
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = ROOT / "output/figures"
INPUTS = ROOT / "experiments/figures/data"
SURVEY = ROOT / "experiments/regulation/data"
DEFAULT_COMPANION = ROOT
sys.path.insert(0, str(ROOT / "src/daisyworld"))

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import font_manager
import diagrams as d                       # constants and growth function of the model
from diagrams import plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle

# ---- one style for the five figures ----
INK, GRAY, LIGHT, PALE = "#1F2328", "#7C858D", "#CDD2D6", "#EFF1F3"
BLUE = "#1B5596"      # the populations the paper follows: gradual cycles, communication, two groups
ORANGE = "#CC6A28"    # the populations they are compared with
CEASED = "#BA4F23"    # reproduction ceased in Figure 3F
LW, THIN, DASH = 1.0, .6, (0, (4, 2.5))
COLUMN, FULL = 5.46, 7.268                 # \linewidth and \fulllength of the journal class, inches
N, LIFE = 8000, 10                         # sites, updates per mean lifetime
available = {f.name for f in font_manager.fontManager.ttflist}
font = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in available)
mpl.rcParams.update({
    "font.family": font, "font.size": 7.5, "axes.labelsize": 7.5, "axes.labelpad": 2.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "axes.linewidth": THIN, "xtick.major.width": THIN, "ytick.major.width": THIN,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "lines.linewidth": LW, "lines.solid_capstyle": "butt", "pdf.fonttype": 42, "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold"})
mpl._mathtext.FontConstantsBase.sup1 = .45      # superscript height; the default sits too high in Arial
DENSITY = LinearSegmentedColormap.from_list("density", ["#FFFFFF", "#CBD0D5", "#8A9299", "#454C53", "#0B0D0F"])
DENSITY.set_over("#0B0D0F")


def check(what, value, printed):
    """Compare a number computed from the plotted data with the number printed in the paper."""
    ok = np.allclose(value, printed, atol=1e-9)
    print(f"    {'ok ' if ok else 'BAD'} {what}: {np.asarray(value).tolist()}" + ("" if ok else f", printed {printed}"))
    if not ok:
        raise SystemExit(f"The paper prints {printed} for: {what}")


def axes(fig, x, y, w, h, bare=False):
    """Axes placed in inches from the lower left corner. A bare one is a drawing measured in inches."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    if bare:
        ax.set(xlim=(0, w), ylim=(0, h), xticks=[], yticks=[]); ax.set_axis_off()
    return ax


def letter(fig, x, y, name, title=""):
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, name, size=9, weight="bold", va="baseline")
    if title:
        fig.text((x + .17) / W, y / H, title, size=7.5, va="baseline")


def density(ax, percent, extent, vmax):
    """Percentages per bin as exact cells: the colors are computed before the image is placed."""
    norm = PowerNorm(.5, vmin=0, vmax=vmax)
    ax.imshow(DENSITY(norm(percent)), origin="lower", extent=extent, aspect="auto", interpolation="none")
    for s in ax.spines.values():
        s.set_visible(True)
    return mpl.cm.ScalarMappable(norm, DENSITY)


def colorbar(fig, box, mappable, ticks):
    cb = fig.colorbar(mappable, cax=axes(fig, *box), extend="max", ticks=ticks)
    cb.outline.set_linewidth(THIN)
    cb.ax.tick_params(labelsize=7, pad=2, size=2)
    cb.ax.set_title("%", fontsize=7, pad=3)


ALBEDO = dict(yticks=[0, .25, .5, .75, 1], yticklabels=["0", "0.25", "0.5", "0.75", "1"])


# ---- Figure 1 ----
def shade(a):
    return (.10 + .88 * a,) * 3


def daisy(ax, x, y, a, r=.047):
    ax.add_patch(Circle((x, y), r, facecolor=shade(a), edgecolor=INK, lw=.5, zorder=4))


def line(ax, x, y, color=GRAY, lw=.5, **kw):
    ax.plot(x, y, color=color, lw=lw, solid_capstyle="butt", **kw)


def arrow(ax, p, q, color=INK, lw=.8, ls="-", z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.6,head_width=1.5", mutation_scale=1, lw=lw, ls=ls,
                                 color=color, shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt", zorder=z))


def surface(ax):
    """Panel A. Light and infrared cross the boundary; one temperature joins the sites."""
    x0, x1, y0, y1 = .02, 4.52, .09, 1.52
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=GRAY, lw=.7, ls=DASH))
    ax.text(x0 + .08, y1 + .06, "World: star and space", va="bottom")
    ax.text(x0 + .08, y1 - .07, "Gaia: living surface and climate", va="top")
    d_, l_ = d.DARK, d.LIGHT
    row = [d_, l_, d_, d_, l_, l_, d_, l_, d_, l_, l_, d_, l_, d_, d_, l_, d_, l_, l_, d_, d_, l_, d_, l_]
    pitch, y = .152, .90
    xs = (x0 + x1) / 2 + pitch * (np.arange(len(row)) - (len(row) - 1) / 2)
    mid, bus = (x0 + x1) / 2, y - .22
    for x, a in zip(xs, row):
        daisy(ax, x, y, a)
        line(ax, [x, x], [y - .047, bus])
    line(ax, [xs[0], xs[-1]], [bus, bus], lw=.8)
    arrow(ax, (mid - .06, bus), (mid - .06, .34), lw=.7)
    arrow(ax, (mid + .06, .34), (mid + .06, bus), lw=.7)
    ax.text(mid - .14, (bus + .34) / 2, "set by all daisies", ha="right", va="center", size=7)
    ax.text(mid + .14, (bus + .34) / 2, "felt by each", ha="left", va="center", size=7)
    ax.text(mid, .22, r"Planetary temperature $T$", ha="center", va="center")
    top, hit = 2.02, xs[9] + pitch / 2
    arrow(ax, (hit - .52, top), (hit - .02, y + .08))
    arrow(ax, (hit + .02, y + .08), (hit + .52, top))
    arrow(ax, (3.80, y + .08), (3.80, top))
    ax.text(hit - .58, top - .10, r"Starlight $SL$", ha="right")
    ax.text(hit + .58, top - .10, r"Reflected light $SLA$")
    ax.text(3.87, top - .10, r"Infrared $\sigma T^4$")


def replacement(ax):
    """Panel D. One vacancy and its filling; a thin line follows each daisy that keeps its site."""
    row = [d.LIGHT, d.DARK, d.DARK, d.LIGHT, d.DARK, d.LIGHT, d.LIGHT, d.DARK, d.LIGHT]
    dead, parent, pitch = 6, 2, .126
    xs, ys = .46 + pitch * np.arange(9), (1.42, .90, .38)
    for k, (y, word) in enumerate(zip(ys, ("Before", "Death", "Birth"))):
        ax.text(0, y, word, va="center")
        for i, (x, a) in enumerate(zip(xs, row)):
            if k and i != dead:
                line(ax, [x, x], [y + .047, ys[k - 1] - .047], color=LIGHT)
            if k == 1 and i == dead:
                ax.add_patch(Circle((x, y), .047, facecolor="white", edgecolor=INK, lw=.6, ls=(0, (1.6, 1.3)), zorder=4))
            else:
                daisy(ax, x, y, d.DARK + .09 if k == 2 and i == dead else a)
    arrow(ax, (xs[parent] + .042, ys[1] - .034), (xs[dead] - .046, ys[2] + .036))
    ax.text(xs[-1] + .11, (ys[1] + ys[2]) / 2, "parent drawn\nby weight", va="center", size=7, linespacing=1.15)
    ax.text(xs[-1] + .047, ys[2] - .16, "offspring inherits the shade", ha="right", va="center", size=7)


def setup():
    fig = plt.figure(figsize=(FULL, 4.30))
    x1, x2, x3, w1, w3, h, low, up = .40, 2.50, 5.24, 1.72, 1.94, 1.27, .40, 2.44
    for x, y, a in [(.02, 4.17, "A"), (x3 - .40, 4.17, "B"), (.02, 1.80, "C"), (x2, 1.80, "D"), (x3 - .40, 1.80, "E")]:
        letter(fig, x, y, a)
    surface(axes(fig, .20, 2.05, 4.60, 2.10, bare=True))

    B = axes(fig, x3, up, w3, 1.62)
    half, a = 1 / np.sqrt(d.K), np.array([0, 1.])
    B.axhspan(d.TOPT - half, d.TOPT + half, color=PALE, lw=0)
    B.axhline(d.TOPT, color=GRAY, lw=THIN, ls=DASH)
    for t in (d.HOT, d.COLD):
        B.plot(a, t + d.Q * (.5 - a), color=INK, zorder=2)
        for s in (d.DARK, d.LIGHT):
            B.plot(s, t + d.Q * (.5 - s), "o", ms=5, mfc=shade(s), mec=INK, mew=.6, zorder=4)
    B.text(.98, 309.7, "planet at 308 K", ha="right", va="center", size=7)
    B.text(.02, 281.6, "planet at 283 K", va="center", size=7)
    B.set(xlim=(0, 1), ylim=(268, 324), xticks=[0, d.DARK, .5, d.LIGHT, 1], xticklabels=["0", "0.15", "0.5", "0.85", "1"],
          yticks=[275, d.TOPT, 315], yticklabels=["275", "295.5", "315"], xlabel=r"Albedo of the daisy $a$", ylabel="Daisy temperature (K)")
    check("A0, the founding gray", round(d.A0, 3), .626)
    check("dark and light daisies relative to the planet (K)", [d.Q * (.5 - d.DARK), d.Q * (.5 - d.LIGHT)], [7, -7])

    t = np.linspace(270, 321, 1021)
    weight = lambda t, s: d.beta(np.asarray(t) + d.Q * (.5 - s))
    C, E = axes(fig, x1, low, w1, h), axes(fig, x3, low, w3, h)
    for ax, height in ((C, 1), (E, 5)):
        ax.vlines((d.COLD, d.TOPT, d.HOT), 0, height, color=LIGHT, lw=THIN, zorder=0)
        ax.set(xlim=(270, 321), xticks=[d.COLD, d.TOPT, d.HOT], xticklabels=["283", "295.5", "308"], xlabel="Planetary temperature (K)")
    for s, c, x, word in ((d.DARK, INK, 288.5, "dark"), (d.LIGHT, GRAY, 302.5, "light")):
        C.plot(t, weight(t, s), color=c)
        C.text(x, 1.05, word, ha="center", va="bottom", size=7)
        for v in (d.COLD, d.HOT):
            C.plot(v, weight(v, s), "o", ms=5, mfc=shade(s), mec=INK, mew=.6, zorder=5, clip_on=False)
    C.set(ylim=(-.04, 1.2), yticks=[0, .5, 1], yticklabels=["0", "0.5", "1"], ylabel=r"Reproductive weight $w$")
    at = {v: (float(weight(v, d.DARK)), float(weight(v, d.LIGHT))) for v in (d.COLD, d.TOPT, d.HOT)}
    check("only dark reproduce at 283 K, only light at 308 K", [at[d.COLD][1], at[d.HOT][0]], [0, 0])
    check("difference of the two weights at 295.5 K", at[d.TOPT][0] - at[d.TOPT][1], 0)
    replacement(axes(fig, x2, 0, 2.2, 1.72, bare=True))

    dark, light = weight(t, d.DARK), weight(t, d.LIGHT)          # Equation S20 with equal numbers of both shades
    mean = (dark + light) / 2
    for w, c in ((dark, INK), (light, GRAY)):
        E.plot(t, np.divide(100 * d.R * .25 * w, mean, out=np.full(len(t), np.nan), where=mean > 1e-9), color=c)
    E.text(270.8, 5.35, "dark replaces\nlight: warming", va="bottom", size=7, linespacing=1.15)
    E.text(320.8, 5.35, "light replaces\ndark: cooling", va="bottom", ha="right", size=7, linespacing=1.15)
    E.set(ylim=(-.2, 6.2), yticks=[0, 2.5, 5], yticklabels=["0", "2.5", "5"], ylabel="Sites per update (%)")
    return fig


# ---- Figure 2 ----
def periods(ax, y=1.04):
    """Names of the three parts of the light history above an axis in lifetimes."""
    for t, word in ((69, "Cycles"), (318, "Steady light"), (567, "Replay")):
        ax.text(t, y, word, ha="center", va="bottom", transform=ax.get_xaxis_transform())


def histogram_percent(hist):
    """Return one column per census. A uint16 product would wrap at 656 daisies."""
    percent = 100.0 * hist.T / N
    np.testing.assert_allclose(percent.sum(axis=0), 100.0, rtol=0, atol=1e-10)
    return percent


def polarization_rows(ax, values, *, cycle=False, color=BLUE):
    """Align the index with a census (Figure 2C) or the midpoint of a cycle (Figure 4A,B)."""
    labels = values.index.to_numpy()
    x = labels - .5 if cycle else labels
    ax.set_xticks(x)
    ax.tick_params(labelbottom=False, bottom=True)
    left, top, bottom = (-.062, -.100, -.209) if cycle else (-.037, -.112, -.234)
    for y, title, ink, items, weight in [
            (top, "Cycle" if cycle else "Time", "#36404D", [str(i) for i in labels], "normal"),
            (bottom, "Π", color, [f"{v:.2f}" for v in values], "bold")]:
        ax.text(left, y, title, ha="right", va="center", color=ink,
                transform=ax.transAxes, fontsize=7.1)
        for t, item in zip(x, items):
            ax.text(t, y, item, ha="center", va="center", color=ink, weight=weight,
                    transform=ax.get_xaxis_transform(), fontsize=7.1)


def exposure(data, experiments):
    fig = plt.figure(figsize=(COLUMN, 5.057))
    A, B = axes(fig, .52, 3.857, 1.95, 1.04), axes(fig, 3.24, 3.857, 1.95, 1.04)
    letter(fig, .02, 4.917, "A"); letter(fig, 2.72, 4.917, "B")
    status, u = pd.read_csv(data / "status.csv"), np.arange(1381)
    for name, delay, c, word, last in (("gradual", 0, BLUE, "Gradual", 83), ("late", 14, ORANGE, "Delayed", 25)):
        steps = status.loc[status.history == name, "steps"].to_numpy()
        alive = (steps[:, None] >= u).sum(axis=0)
        check(f"{word}: populations at the start and the end", [alive[0], alive[-1]], [100, last])
        if name == "gradual":
            check("gradual populations reproducing after cycles 17 and 26", alive[[510, 780]], [100, 94])
        amplitude = 50 * np.clip((u / 30 - delay) / (28 - delay), 0, 1)
        A.plot(u[:841] / LIFE, amplitude[:841], color=c)
        A.plot(u[840:] / LIFE, amplitude[840:], color=c, ls="-" if name == "gradual" else (0, (3, 3)))   # identical from here on
        B.step(u / LIFE, alive, where="post", color=c)
        B.text(140, alive[-1], str(alive[-1]), va="center", size=7)
    A.text(37, 29, "Gradual", ha="right", color=BLUE, size=7); A.text(66, 15, "Delayed", color=ORANGE, size=7)
    B.text(136, 88, "Gradual", ha="right", color=BLUE, size=7); B.text(136, 30, "Delayed", ha="right", color=ORANGE, size=7)
    for ax in (A, B):
        ax.set(xlim=(0, 138), xticks=[0, 42, 84, 138], xlabel="Time (daisy lifetimes)")
        ax.axvspan(84, 138, color=PALE, lw=0, zorder=-2)
    A.set(ylim=(-1.5, 54), yticks=[0, 25, 50], ylabel="Amplitude (% of mean)")
    B.set(ylim=(0, 106), yticks=[0, 25, 50, 75, 100], ylabel="Runs with continued\nreproduction")

    # Keep the original unsigned counts until the floating-point conversion below.
    with np.load(data / "trajectories.npz") as z:
        a, b, c = [z["gradual_7_" + part] for part in ("initial", "constant", "restore")]
    hist = np.concatenate((a, b[1:], c[1:]))
    with np.load(experiments / "controls/data/profiles.npz") as z:
        assert np.array_equal(hist, z["630_clip"])
    assert hist.shape == (213, 100) and (hist.sum(axis=1) == N).all() and np.array_equal(a[-1], b[0]) and np.array_equal(b[-1], c[0])
    percent = histogram_percent(hist)
    print(f"    C: {(percent > 12).sum()} cells above 12%, largest {percent[:, 1:].max():.1f}% after the founding census")
    C = axes(fig, .52, 1.877, 4.36, 1.30)
    letter(fig, .02, 3.227, "C"); periods(C)
    m = density(C, percent, (-1.5, 637.5, 0, 1), 12)
    for t in (138, 498):
        C.axvline(t, color=INK, lw=THIN, ls=DASH)
    C.set(xlim=(0, 636), ylabel="Individual albedo", **ALBEDO)
    census = pd.read_csv(INPUTS / "polarization_seed7.csv").set_index("time")
    assert np.array_equal(census.index, np.arange(0, 637, 3)) and census.pi.between(0, 1).all()
    values = census.loc[[0, 138, 198, 318, 498, 636], "pi"]
    check("C: index at each marked census", values.round(2), [0, .82, .47, .08, .06, .83])
    polarization_rows(C, values)
    colorbar(fig, (4.99, 1.877, .08, 1.30), m, [0, 1, 4, 9, 12])

    fast = experiments / "fast_cycles/data"
    trials = pd.read_csv(fast / "learning.csv")[["time", "seed", "split"]].merge(
        pd.read_csv(fast / "intact.csv").query('condition == "training"').drop(columns="split"), on=["time", "seed"], validate="1:1")
    check("D: preparations and failures", [len(trials), int(trials.error2.isna().sum())], [3901, 4])
    trials["two"], trials["nine"] = 2 * trials.error2 <= trials.error0, 2 * trials.error9 <= trials.error0
    counts = trials.groupby("time")[["split", "nine", "two"]].sum()
    check("D: two peaks, halved at nine, halved at two, after cycle 17", counts.loc[510], [83, 79, 0])
    check("D: the same after cycle 26", counts.loc[780], [80, 83, 83])
    D = axes(fig, .52, .38, 4.67, .90)
    letter(fig, .02, 1.33, "D")
    for t in (17, 26):
        D.axvline(t, color=GRAY, lw=THIN, ls=DASH, zorder=0)
    for col, c, face in (("split", GRAY, "white"), ("nine", INK, INK), ("two", BLUE, BLUE)):
        D.plot(counts.index / 30, counts[col], "-o", color=c, ms=3.6 if col == "split" else 2, mfc=face, mew=.7, clip_on=False)
    D.text(14.1, 62, "Two peaks", ha="right", color="#5B636A", size=7)
    D.text(14.1, 44, "Error halved at update 9", ha="right", size=7)
    D.text(26.6, 44, "Error halved at update 2", color=BLUE, size=7)
    D.set(xlim=(-.5, 46.5), xticks=[0, 10, 17, 26, 36, 46], ylim=(-4, 89), yticks=[0, 40, 83],
          xlabel="Completed cycles of gradual exposure", ylabel="Runs out of 83")
    return fig


# ---- Figure 3 ----
def phase():
    from phase import BINS, SEEDS, load_map, map_frequencies

    z = load_map()
    with np.load(ROOT / "src/daisyworld/inputs/figure_samples.npz") as s:
        z.update({k: s[k] for k in ("pers", "gray", "two")})
    fig = plt.figure(figsize=(COLUMN, 5.24))
    amp, L0 = .63, d.L0
    y1, h1, y2, h2, y3, h3 = 4.04, .98, 2.38, 1.12, .40, 1.14
    A, B, C = axes(fig, .46, y1, 1.10, h1), axes(fig, 2.10, y1, 1.25, h1), axes(fig, 3.88, y1, 1.50, h1)
    for x, y, a in [(.02, 5.11, "A"), (1.72, 5.11, "B"), (3.50, 5.11, "C"), (.02, 3.54, "D"), (2.80, 3.54, "E"), (.02, 1.82, "F")]:
        letter(fig, x, y, a)

    def bars(ax, edges, values, color):
        ax.stairs(100.0 * values / values.sum(), edges, fill=True, color=color, lw=0)

    t, x = np.linspace(0, 1, 401), np.linspace(-1, 1, 61)
    for lo, hi in ((-1, -.6), (.6, 1)):
        A.axhspan(L0 + amp * lo, L0 + amp * hi, color=PALE, lw=0)
        B.axvspan(L0 + amp * lo, L0 + amp * hi, color=PALE, lw=0)
    A.plot(t, L0 + amp * np.sin(2 * np.pi * t), color=INK)
    A.set(xlim=(0, 1), ylim=(.56, 1.96), xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"], yticks=[.63, 1.26, 1.89],
          xlabel="Fraction of cycle", ylabel=r"Relative irradiance $L$")
    bars(B, L0 + amp * x, np.diff(np.arcsin(x)) / np.pi, GRAY)
    B.set(xlim=(.60, 1.92), ylim=(0, 8.7), xticks=[.63, 1.26, 1.89], yticks=[0, 4, 8], xlabel=r"Relative irradiance $L$", ylabel="Time (%)")
    bars(C, BINS, z["pooled"], GRAY)
    for v in z["limits"]:
        C.axvline(v, color=INK, ls=(0, (1.2, 1.5)), lw=.8)
    C.set(xlim=(0, 1), ylim=(0, 5.3), xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"], yticks=[0, 2, 4], xlabel="Individual albedo", ylabel="Daisies (%)")
    check("C: range of uniform albedos", np.round(z["limits"], 2), [.21, .77])
    print(f"    C: share of daisies outside that range {z['outside'] / z['pooled'].sum():.3f} (text: nearly half)")

    D, E = axes(fig, .46, y2, 2.05, h2), axes(fig, 3.24, y2, 2.14, h2)
    bars(D, BINS, z["slow"], LIGHT)
    D.stairs(100.0 * z["fast"] / z["fast"].sum(), BINS, color=BLUE, lw=LW, clip_on=False)
    D.text(.60, 9.75, r"$P$ = 400 lifetimes", ha="center", size=7); D.text(.03, 5.6, r"$P$ = 4 lifetimes", color=BLUE, size=7)
    D.set(xlim=(0, 1), ylim=(0, 10.8), xticks=ALBEDO["yticks"], xticklabels=ALBEDO["yticklabels"], yticks=[0, 5, 10],
          xlabel="Individual albedo", ylabel="Daisies (%)")
    assert z["gray"].shape == z["two"].shape == (20, 24)
    E.axhline(.35, color=INK, ls=(0, (1.2, 1.5)), lw=.8)
    for key, c, face, y, word in (("two", ORANGE, "white", .80, "Two groups of founders"), ("gray", BLUE, BLUE, .95, "Founders near gray")):
        m, s = z[key].mean(1), z[key].std(1)
        E.fill_between(z["pers"] / LIFE, m - s, m + s, lw=0, color=c, alpha=.16)
        E.plot(z["pers"] / LIFE, m, "-o", color=c, ms=2.8, mfc=face, mew=.7)
        E.text(.04, y, word, color=c, size=7, va="center", transform=E.transAxes)
    E.set(xscale="log", xlim=(560, 2.1), ylim=(-.05, 1.12), xticks=[400, 40, 4], xticklabels=["400", "40", "4"], yticks=[0, .5, 1],
          yticklabels=["0", "0.5", "1"], xlabel="Period (daisy lifetimes)", ylabel="Split score")
    E.minorticks_off()

    logp, swing = np.log(z["periods"] / LIFE), 100 * z["amps"] / L0
    fills = ("#D8DFE4", "#275994", CEASED)                             # the colors of the earlier figure
    fig.legend(handles=[Patch(fc=c, label=s) for c, s in zip(fills, ("Survived without a split", "Split", "Reproduction ceased"))],
               loc="center", bbox_to_anchor=(2.92 / COLUMN, 1.86 / 5.24), ncol=3, frameon=False, handlelength=1, columnspacing=1.6, handletextpad=.5)
    # As in the earlier figure, the outcome frequencies are interpolated before the colors are mixed.
    x, y = (np.linspace(v[0], v[-1], 1 + 36 * (len(v) - 1)) for v in (logp, swing))
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    at = {k: (int(abs(z["amps"] - a).argmin()), int(abs(z["periods"] / LIFE - p).argmin()))
          for k, (a, p) in {"slow": (.625, 37.5), "main": (.625, 3.5), "fast": (.625, 1.4), "low": (.24 * L0, .8)}.items()}
    survived = SEEDS - z["split"][1] - z["failed"][1]
    check("F: at 50%, periods 37.5, 3.5 and 1.4: no split, split, ceased",
          [survived[at["slow"]], z["split"][1][at["main"]], z["failed"][1][at["fast"]]], [40, 40, 40])
    check("F: split at 24% and 0.8 lifetime", z["split"][1][at["low"]], 40)
    check("F: periods, amplitudes, runs", [len(logp), len(swing), z["split"].size * SEEDS], [22, 15, 39600])
    check("F: runs that stopped, runs that split", [z["failed"].sum(), z["split"].sum()], [13175, 7643])
    for i, sd in enumerate(z["mut"]):
        ax = axes(fig, .46 + i * 1.72, y3, 1.48, h3)
        share = np.stack((SEEDS - z["split"][i] - z["failed"][i], z["split"][i], z["failed"][i]), axis=-1) / SEEDS
        field = map_frequencies(logp, swing, share, x, y)
        ax.imshow(field @ np.array([to_rgb(c) for c in fills]), extent=(x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy),
                  origin="lower", aspect="auto", interpolation="none")
        ax.contour(x, y, field[..., 1], levels=[.5], colors="white", linewidths=.7)
        ax.set(xlim=(x[-1], x[0]), ylim=(swing[0], swing[-1]), xticks=np.log([400, 37.5, 3.5, .8]), xticklabels=["400", "37.5", "3.5", "0.8"],
               yticks=[20, 35, 50, 65, 79], yticklabels=["20", "35", "50", "65", "79"] if i == 0 else [])
        for s in ax.spines.values():
            s.set_visible(True)
        ax.set_title(f"Mutation SD {sd:.3f}", fontsize=7.5, pad=4)
        if i == 0:
            ax.set_ylabel("Amplitude (% of mean)")
        if i == 1:
            for color, width in ((INK, 1.6), ("white", .8)):
                ax.scatter(np.log([37.5, 3.5, 1.4]), [100 * .625 / L0] * 3, s=17, facecolors="none", edgecolors=color, linewidths=width, zorder=4)
            ax.set_xlabel("Period (daisy lifetimes, shorter cycles to the right)")
    return fig


# ---- Figure 4 ----
def restoration(folder=SURVEY):
    hist, samples = pd.read_csv(folder / "shade_cycles.csv"), pd.read_csv(folder / "feedback_cycles.csv.gz")
    indices = pd.read_csv(INPUTS / "polarization_cycles.csv")
    fig = plt.figure(figsize=(COLUMN, 3.49))
    for x, mode, name, title in ((.52, "closed", "A", "Evolution with communication"), (2.98, "separate", "B", "Evolution without communication")):
        letter(fig, x - .50 if name == "A" else x - .28, 3.35, name, title)
        ax = axes(fig, x, 1.78, 1.95, 1.46)
        h = hist[hist.evolution == mode].sort_values("cycle")
        counts = h.iloc[:, 2:].to_numpy()
        assert h.cycle.tolist() == list(range(1, 47)) and counts.shape == (46, 100) and (counts.sum(1) == 30 * 100 * N).all()
        m = density(ax, 100.0 * counts.T / counts.sum(1), (0, 46, 0, 1), 8)
        ax.axvline(28, color=INK, lw=THIN, ls=DASH)
        ax.set(xlim=(0, 46), **ALBEDO)
        medians = indices[indices.evolution.eq(mode)].set_index("cycle").pi
        assert np.array_equal(medians.index, np.arange(1, 47)) and medians.between(0, 1).all()
        values = medians.loc[[1, 10, 20, 28, 37, 46]]
        expected = [0, .01, .03, .20, .32, .32] if name == "A" else [0, .01, .04, .36, .62, .75]
        check(f"{name}: median polarization at each marked cycle", values.round(2), expected)
        polarization_rows(ax, values, cycle=True, color=BLUE if name == "A" else "#AE4D0A")
        if name == "A":
            ax.set_ylabel("Individual albedo")
        else:
            ax.set_yticklabels([])
    colorbar(fig, (5.04, 1.78, .08, 1.46), m, [0, 1, 2, 4, 8])

    C = axes(fig, .52, .40, 4.41, .80)
    letter(fig, .02, 1.28, "C")
    C.vlines([7.5, 15, 22.5], -5, 106, color=LIGHT, lw=THIN, zorder=0)
    levels = d.L0 + .36 * np.sin(2 * np.pi * np.arange(30) / 30)
    gray = np.sqrt(np.mean((d.TOPT * (levels / d.L0)**.25 - d.TOPT)**2))
    check("RMS error of fixed gray over the test cycle (K)", round(gray, 1), 15.2)
    for mode, c, size, face, passed, each in (("separate", ORANGE, 3.8, "white", 1588, [14, 17]), ("closed", BLUE, 2, BLUE, 3000, [30, 30])):
        z = samples[(samples.test == "closed") & (samples.evolution == mode)]
        missed, error = z.pivot(index="phase", columns="seed", values="miss1"), z.pivot(index="phase", columns="seed", values="rms1")
        assert missed.shape == error.shape == (30, 100) and not missed.isna().any().any() and not error.isna().any().any()
        success = missed.eq(0) & error.lt(gray)                            # reproduced throughout, closer than fixed gray
        check(f"C: completed and passed, evolution {mode}", [int(missed.eq(0).sum().sum()), int(success.sum().sum())], [passed] * 2)
        check("C: fewest and most successes of one population", [success.sum().min(), success.sum().max()], each)
        n = success.sum(axis=1)
        C.plot(range(31), n.loc[[30, *range(1, 31)]], "-o", color=c, ms=size, mfc=face, mew=.7, clip_on=False)
    C.text(.4, 92, "Communication\nthroughout", color=BLUE, size=7, va="top", linespacing=1.15)
    C.text(8.4, 92, "Restored at test", color=ORANGE, size=7, va="top")
    C.set(xlim=(0, 30), ylim=(-5, 106), yticks=[0, 50, 100], ylabel="Successes\nout of 100", xlabel="Sunlight at the start of the test",
          xticks=[0, 7.5, 15, 22.5, 30], xticklabels=["Mean, rising", "Brightest", "Mean, falling", "Dimmest", "Mean, rising"])
    return fig


# ---- Figure 5 ----
def paired():
    fig = plt.figure(figsize=(COLUMN, 1.88))
    A, B = axes(fig, .52, .38, 1.95, 1.33), axes(fig, 3.42, .38, 1.96, 1.33)
    letter(fig, .02, 1.74, "A"); letter(fig, 2.80, 1.74, "B")
    # Counts from the two matched seed-7 states in transfer.pairs(), after preparation.
    shades = pd.read_csv(INPUTS / "shades_seed7.csv")
    np.testing.assert_allclose(shades.albedo_from, np.arange(40) / 40)
    for col, c, x, y, word in (("with_cycles", BLUE, .17, 8.0, "With cycles"), ("without_cycles", ORANGE, .53, 13.5, "Without cycles")):
        assert shades[col].sum() == N and len(shades) == 40
        p, edges = 100 * shades[col] / N, np.linspace(0, 1, 41)
        A.stairs(p, edges, fill=True, color=c, alpha=.28, lw=0)
        A.stairs(p, edges, color=c, lw=.8, clip_on=False)
        A.text(x, y, word, color=c, size=7, ha="center" if x < .3 else "right")
        print(f"    A: {word}, mean of the binned shades {np.average(edges[:-1] + .0125, weights=p):.3f} (common mean {d.A0:.3f})")
    A.axvline(d.A0, color=INK, lw=THIN, ls=DASH, ymax=.86)
    A.text(d.A0, 27.2, "Mean", ha="center", size=7)
    A.set(xlim=(0, 1), ylim=(0, 31), xticks=ALBEDO["yticks"], xticklabels=ALBEDO["yticklabels"], yticks=[0, 10, 20, 30],
          xlabel="Individual albedo", ylabel="Daisies (%)")
    rows = pd.read_csv(ROOT / "experiments/paired/data/seeds.csv").query("matched == 1")
    for y, probe, medians in ((1, "changed", [1.8, 7.8]), (0, "steady", [1.7, .2])):
        e = rows[rows.probe == probe][["gradual_rms", "weather_rms"]].to_numpy()
        lo, med, hi = np.percentile(e, [10, 50, 90], axis=0)
        check(f"B: medians with and without cycles, light {probe}", np.round(med, 1), medians)
        check("B: pairs, pairs in the stated order", [len(e), int((e[:, 0] < e[:, 1] if y else e[:, 0] > e[:, 1]).sum())], [83, 83])
        for j, (c, word) in enumerate(((BLUE, "With cycles"), (ORANGE, "Without cycles"))):
            B.plot([lo[j], hi[j]], [y, y], color=c, lw=1.4)
            B.plot(med[j], y, "o", color=c, ms=4.4, mew=0)
            B.text(med[j], y + .13, f"{med[j]:.1f}", ha="center", va="bottom", size=7)
            if y:
                B.text(med[j] if j == 0 else 8.8, y + .36, word, color=c, ha="center" if j == 0 else "right", va="bottom", size=7)
    B.set(xlim=(0, 8.8), ylim=(-.45, 1.75), yticks=[0, 1], yticklabels=["Light\nunchanged", "Light\nchanged"], xticks=[0, 2, 4, 6, 8],
          xlabel="RMS error (K)")
    B.tick_params(axis="y", length=0, pad=6, labelsize=7.5)
    B.spines["left"].set_visible(False)
    return fig


def time_course(data, course_path):
    old = pd.read_csv(data / "learning.csv")
    ids = set(old.query("history=='gradual' and matched==0 and survives==1").seed)
    frame = pd.read_csv(course_path)
    frame = frame[frame.seed.isin(ids)]
    assert len(frame) == 78 * 63 * 2 and not frame.duplicated(["seed", "arm", "lifetime"]).any()
    failed = frame.loc[frame.prep != 10, ["seed", "lifetime", "arm", "prep"]]
    assert failed.values.tolist() == [[101, 108, "cycles", 0]]
    use = frame[frame.groupby(["seed", "lifetime"]).prep.transform("min") == 10]
    check("C,D: pairs, dates, pairs left at lifetime 108", [len(ids), use.lifetime.nunique(), use[use.lifetime == 108].seed.nunique()], [78, 63, 77])
    fig = plt.figure(figsize=(COLUMN, 2.17))
    dates = [0, 138, 498, 636]
    for name, key, bottom, top, words in (("C", "step9", 1.29, 10.1, "light changed"), ("D", "steady9", .38, 7.1, "light unchanged")):
        ax = axes(fig, .52, bottom, 4.80, .68)
        letter(fig, .02, bottom + .72, name)
        for t in dates[1:3]:
            ax.axvline(t, color=GRAY, lw=THIN, ls=DASH, zorder=1)
        for arm, c in (("control", ORANGE), ("cycles", BLUE)):
            g = use[use.arm == arm].groupby("lifetime")[key].quantile([.1, .5, .9]).unstack()
            ax.fill_between(g.index, g[.1], g[.9], color=c, lw=0, alpha=.18)
            ax.plot(g.index, g[.5], "-o", color=c, ms=1.6, mew=0, clip_on=False)
            if arm == "cycles":
                med = g.loc[dates, .5]
                ax.plot(dates, med, "o", mec=c, mew=.9, ms=4, mfc="white", zorder=6, clip_on=False)
                if name == "C":
                    check("C: medians at the four dates", med.round(1), [9.0, 1.9, 7.7, 2.0])
                else:
                    check("D: medians before and after steady light", med.round(1).iloc[1:3], [1.8, .3])
        ax.set(xlim=(0, 636), ylim=(0, top), xticks=[0, 138, 318, 498, 636], yticks=[0, 4, 8] if name == "C" else [0, 3, 6], ylabel=f"RMS error (K),\n{words}")
        if name == "C":
            periods(ax)
            ax.set_xticklabels([])
            ax.text(222, 2.4, "With cycles", color=BLUE, size=7); ax.text(150, 8.75, "Without cycles", color=ORANGE, size=7)
        else:
            ax.set_xlabel("Time (daisy lifetimes)")
    return fig


def main(argv=None):
    if not __debug__:
        raise RuntimeError("Run without -O so that verification remains enabled.")
    names = ("setup", "polarization", "phase", "restoration", "paired", "course")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIG)
    parser.add_argument("--companion", type=Path, default=DEFAULT_COMPANION)
    parser.add_argument("--only", choices=names, nargs="+", default=names)
    parser.add_argument("--data", type=Path, default=SURVEY, help="Local observations for Figure 4")
    parser.add_argument("--preview", type=Path, help="Directory for PNG previews")
    parser.add_argument("--check", type=Path, help="Optional directory containing figcheck's overlap.py")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    if args.check:
        sys.path.insert(0, str(args.check))
        import overlap

    data = args.companion / "src/daisyworld/data/gray"
    experiments = args.companion / "experiments"
    draws = {
        "setup": setup,
        "polarization": lambda: exposure(data, experiments),
        "phase": phase,
        "restoration": lambda: restoration(args.data),
        "paired": paired,
        "course": lambda: time_course(data, experiments / "learning/data/course.csv.gz"),
    }
    for name in args.only:
        print(name)
        fig = draws[name]()
        width = FULL if name == "setup" else COLUMN
        assert np.isclose(fig.get_figwidth(), width)
        if args.check:
            issues = overlap.check(fig, name=name, textwidth_in=fig.get_tightbbox().width,
                                   min_pt=6.5, tol=.05, check_clipping=True)
            if issues:
                raise SystemExit(f"Review {name} before saving: {issues}")
        # The two grayscale bars in the polarization figures use a 360 dpi raster.
        dpi = 360 if name in ("polarization", "restoration") else "figure"
        fig.savefig(args.out / f"{name}.pdf", dpi=dpi, metadata={"CreationDate": None, "ModDate": None})
        if args.preview:
            fig.savefig(args.preview / f"{name}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
