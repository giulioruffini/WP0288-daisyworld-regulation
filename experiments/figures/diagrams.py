"""Model constants for Figure 1 and the western intervention in Figure S16."""
import csv
import gzip

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Curve


INK, BLUE, RUST, TEAL = "#172F42", "#275994", "#B24B21", "#05766F"
GOLD, GRID, PALE, STEEL = "#A06C11", "#D7E0E6", "#DDF0E9", "#627887"
FULL = 7.268                       # \fulllength of the journal class, inches
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.4, "axes.labelsize": 8.4, "axes.labelpad": 3,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": STEEL, "axes.linewidth": .7,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "lines.solid_capstyle": "round", "pdf.fonttype": 42, "savefig.facecolor": "white",
    "mathtext.fontset": "dejavusans"})

# ---- the model of the paper ----
S, SIGMA, Q, K, TOPT, L0, R = 917., 5.67e-8, 20., .003265, 295.5, 1.26, .1
A0 = 1 - SIGMA * TOPT**4 / (S * L0)
assert round(A0, 3) == .626
beta = lambda t: np.maximum(0, 1 - K * (np.asarray(t, float) - TOPT)**2)
DARK, LIGHT, COLD, HOT = .15, .85, 283., 308.


def tint(c, f):
    return tuple(1 - f * (1 - x) for x in to_rgb(c))


def shade(a):
    """Gray level of a daisy of albedo a. Black and white stay distinguishable from ink and paper."""
    g = .16 + .80 * a
    return (g, g, g)


def axes(fig, x, y, w, h, bare=False):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    if bare:                      # a drawing in inches
        ax.set(xlim=(0, w), ylim=(0, h), xticks=[], yticks=[]); ax.set_axis_off()
    return ax


def heading(fig, x, y, letter, title):
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, letter, size=9.8, weight="bold", va="baseline")
    fig.text((x + .19) / W, y / H, title, size=8.8, weight="bold", va="baseline")


def daisy(ax, x, y, r, a, **kw):
    ax.add_patch(Circle((x, y), r, facecolor=shade(a), edgecolor=INK, lw=.7, zorder=4, **kw))


def sites(ax, x0, y0, w, albedos, r=.36, ground=True):
    """A row of equal sites. None marks a vacancy."""
    for i, a in enumerate(albedos):
        x = x0 + i * w
        ax.add_patch(Rectangle((x, y0), w, w, facecolor="none", edgecolor=STEEL, lw=.55, zorder=3))
        if a is not None:
            daisy(ax, x + w / 2, y0 + w / 2, r * w, a)


def arrow(ax, p, q, color=INK, lw=1.0, ls="-", rad=0., head=7, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, ls=ls, color=color,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=z))


def band(ax, p, q, width, color, head=.11):
    """A flux drawn as an arrow whose shaft has the given width."""
    p, q = np.array(p, float), np.array(q, float)
    u = (q - p) / np.linalg.norm(q - p); n = np.array([-u[1], u[0]])
    b = q - head * u; h = width / 2 + .055
    pts = [p + n * width / 2, b + n * width / 2, b + n * h, q, b - n * h, b - n * width / 2, p - n * width / 2]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=2))


def temperature_of_a_daisy(ax, w, h):
    """Local temperature against albedo at two planetary temperatures. The axes measure w by h inches."""
    half = 1 / np.sqrt(K)
    ax.axhspan(TOPT - half, TOPT + half, color="#EEF2F5", lw=0, zorder=0)
    ax.axhline(TOPT, color=STEEL, lw=.8, ls=(0, (4, 2.5)), zorder=1)
    a = np.array([0, 1.])
    for t, c in ((HOT, RUST), (COLD, BLUE)):
        ax.plot(a, t + Q * (.5 - a), color=c, lw=1.5, zorder=2)
        for s in (DARK, LIGHT):
            ax.plot(s, t + Q * (.5 - s), "o", ms=6.2, mfc=shade(s), mec=INK, mew=.7, zorder=4)
        slope = np.degrees(np.arctan2(-Q / 56 * h, w))
        ax.text(.50, t + (3.6 if t == HOT else -3.8), f"planet at {t:g} K", size=7.8, rotation=slope,
                ha="center", va="center", rotation_mode="anchor")
    ax.set(xlim=(0, 1), ylim=(268, 324), xticks=[0, DARK, .5, LIGHT, 1], yticks=[275, TOPT, 315],
           xlabel=r"Albedo of the daisy  $a$", ylabel="Daisy temperature (K)")
    ax.set_xticklabels(["0", ".15", ".5", ".85", "1"]); ax.set_yticklabels(["275", "295.5", "315"])


def climate(ax, up):
    """The horizontal axis shared by the weights and the flows."""
    ax.vlines((COLD, TOPT, HOT), 0, up, color=GRID, lw=.8, zorder=0)
    ax.set(xlim=(270, 321), xticks=[COLD, TOPT, HOT], xlabel="Planetary temperature (K)")
    ax.set_xticklabels(["283", "295.5", "308"])
    return np.linspace(270, 321, 1021)


def weights(ax):
    """Weights of the two daisies marked in the panel on their temperatures."""
    t = climate(ax, 1)
    for s, c, ls in ((DARK, INK, "-"), (LIGHT, TEAL, (0, (4.5, 2)))):
        ax.plot(t, beta(t + Q * (.5 - s)), color=c, lw=1.6, ls=ls, zorder=3)
        for v in (COLD, HOT):
            ax.plot(v, beta(v + Q * (.5 - s)), "o", ms=6.2, mfc=shade(s), mec=INK, mew=.7, zorder=5, clip_on=False)
    ax.text(281.6, 1.09, "dark daisy", ha="center", size=7.8)
    ax.text(309.4, 1.09, "light daisy", ha="center", size=7.8)
    ax.set(ylim=(-.04, 1.22), yticks=[0, .5, 1], ylabel=r"Weight  $w$"); ax.set_yticklabels(["0", ".5", "1"])


def replacement(ax):
    """One vacancy and its filling, in inches."""
    w, x0 = .160, .46
    row = [LIGHT, DARK, DARK, LIGHT, DARK, LIGHT, LIGHT, DARK, LIGHT]
    dead, parent = 6, 2
    for y, word, k in [(1.42, "Before", 0), (.93, "Death", 1), (.32, "Birth", 2)]:
        r_ = list(row)
        if k == 1: r_[dead] = None
        if k == 2: r_[dead] = DARK + .09
        sites(ax, x0, y, w, r_)
        ax.text(0, y + w / 2, word, va="center", size=8.2)
    ax.add_patch(Circle((x0 + (dead + .5) * w, .93 + w / 2), .36 * w, facecolor="white", edgecolor=RUST, lw=.9,
                        ls=(0, (2, 1.4)), zorder=5))
    arrow(ax, (x0 + (parent + .5) * w, .32 + w + .015), (x0 + (dead + .5) * w, .32 + w + .02), TEAL, 1.1, rad=-.42)
    ax.text(x0 + (parent + dead + 1) / 2 * w, .765, "parent drawn by weight", ha="center", va="center", size=7.8)
    ax.text(x0 + 9 * w, .185, "offspring inherits the shade", ha="right", va="center", size=7.8)


def flows(ax):
    """The two flows of the paper's Equation for the change in the light fraction."""
    t = climate(ax, 5)
    p = .5
    wd, wl = beta(t + Q * (.5 - DARK)), beta(t + Q * (.5 - LIGHT))
    mean = (1 - p) * wd + p * wl
    ok = mean > 1e-9
    for num, c, ls in ((wd, INK, "-"), (wl, TEAL, (0, (4.5, 2)))):
        f = np.full(len(t), np.nan); f[ok] = 100 * R * p * (1 - p) * num[ok] / mean[ok]
        ax.plot(t, f, color=c, lw=1.6, ls=ls, zorder=3)
    ax.set(ylim=(-.2, 6.6), yticks=[0, 2.5, 5], ylabel="Sites per update (%)"); ax.set_yticklabels(["0", "2.5", "5"])
    ax.text(271.2, 5.35, "dark replaces\nlight: warming", size=7.8, va="bottom", ha="left", linespacing=1.15)
    ax.text(320.6, 5.35, "light replaces\ndark: cooling", size=7.8, va="bottom", ha="right", linespacing=1.15)


def planet(ax, left=0.):
    """The living surface, its climate and the fluxes that cross its boundary, in inches.
    left moves the surface and the outgoing fluxes toward the label of the starlight."""
    x0, x1, y0, y1 = 1.12 - left, 4.42 - left, .10, 1.80
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=TEAL, lw=1.1, ls=(0, (5, 3))))
    ax.text(x0 + .10, y1 - .19, "Gaia: living surface and climate", size=8.2, color=INK)
    ax.text(.02, 2.10, "World: star and space", size=8.2)
    n, w = 12, .2333
    s0 = (x0 + x1) / 2 - n * w / 2
    level = .98
    sites(ax, s0, level, w, [DARK, LIGHT, DARK, DARK, LIGHT, DARK, LIGHT, LIGHT, DARK, LIGHT, DARK, LIGHT])
    # one shared temperature below the row, joined to every site
    node = ((x0 + x1) / 2, .50)
    for i in range(n):
        x = s0 + (i + .5) * w
        ax.add_patch(PathPatch(Curve([(x, level), (x, level - .30), (node[0] + .30 * (x - node[0]), node[1] + .09), node],
                                     [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4]),
                               facecolor="none", edgecolor=RUST, lw=.9, zorder=2))
    ax.add_patch(Circle(node, .035, color=RUST, zorder=4))
    ax.text(node[0], .335, r"Planetary temperature  $T$", ha="center", va="center", size=8.6)
    ax.text(node[0], .185, "set by all daisies, felt by each", ha="center", va="center", size=8.2)
    # fluxes across the boundary
    arrow(ax, (.30, 1.62), (1.62 - left, level + w + .05), GOLD, 1.4, head=9)
    ax.text(.02, 1.72, r"Starlight  $SL$", size=8.2)
    arrow(ax, (3.20 - left, level + w + .05), (3.50 - left, 2.14), GOLD, 1.4, ls=(0, (4, 2)), head=9)
    ax.text(3.37 - left, 2.13, r"Reflected light  $SLA$", size=8.2, ha="right")
    arrow(ax, (3.98 - left, level + w + .05), (3.98 - left, 2.14), RUST, 1.4, head=9)
    ax.text(4.05 - left, 2.06, r"Infrared  $\sigma T^4$", size=8.2)
    return level


def setup():
    """The schematic and the four panels on individual daisies and their replacements."""
    fig = plt.figure(figsize=(FULL, 4.80))
    x1, x2, x3 = .44, 2.62, 5.24
    w2, w3, h = 1.86, 1.94, 1.40
    up, low = 3.00, .43
    for x, y, a, b in [(.02, 4.62, "A", "The living surface and its climate"), (x3 - .40, 4.62, "B", "Temperature of a daisy"),
                       (.02, 2.05, "C", "Reproductive weight"), (x2, 2.05, "D", "Replacement"),
                       (x3 - .40, 2.05, "E", "Opposing replacements")]:
        heading(fig, x, y, a, b)
    planet(axes(fig, 0, 2.22, FULL, 2.36, bare=True), left=.34)
    temperature_of_a_daisy(axes(fig, x3, up, w3, h), w3, h)
    weights(axes(fig, x1, low, w2 - .14, h))
    replacement(axes(fig, x2, .12, 1.98, 1.84, bare=True))
    flows(axes(fig, x3, low, w3, h))
    return fig


W, H = 5.46, 4.06                           # \linewidth of the journal class
HALF = 1 / np.sqrt(K) / 2                 # half-width of the band, 8.75 K


def trials(companion):
    with gzip.open(companion / "experiments/competition/data/trials.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        out.setdefault(r["stage"], {}).setdefault(int(r["seed"]), {})[int(r["sign"])] = [float(r[k]) for k in ("T_start", "T_live", "T_masked")]
    # stage -> array (seed, dark or light, start / live / masked)
    out = {s: np.array([[v[x][-1], v[x][1]] for x in sorted(v)]) for s, v in out.items()}
    assert all(a.shape == (200, 2, 3) for a in out.values())
    return out


def met(a, k):
    """Histories in which both disturbances end in band after one update."""
    return int((np.abs(a[:, :, k] - TOPT) <= HALF).all(1).sum())


def communication(companion):
    T = trials(companion)
    assert (met(T["cycle46"], 1), met(T["cycle46"], 2), met(T["later"], 1), met(T["steady"], 1)) == (198, 0, 0, 0)
    fig = plt.figure(figsize=(W, H))
    heading(fig, .02, H - .17, "A", "Two regions share a temperature")
    ax = axes(fig, 0, H - 1.86, W, 1.62, bare=True)
    w, y, xw, xe = .262, .86, .30, 3.62
    west = [DARK, LIGHT, DARK, LIGHT, LIGHT, DARK, LIGHT, DARK, LIGHT, DARK]; east = [LIGHT, DARK, DARK, LIGHT, DARK, LIGHT]
    sites(ax, xw, y, w, west); sites(ax, xe, y, w, east)
    for i in (2, 3, 6, 7):                                              # 2,000 of the 5,000 western daisies
        ax.add_patch(Rectangle((xw + i * w, y), w, w, facecolor="none", edgecolor=GOLD, lw=1.7, zorder=6))
    node = ((xw + 10 * w + xe) / 2, .34)
    for x0, n in ((xw, 10), (xe, 6)):
        for i in range(n):
            x = x0 + (i + .5) * w
            ax.add_patch(PathPatch(Curve([(x, y), (x, y - .26), (node[0] + .32 * (x - node[0]), node[1] + .08), node],
                                             [Curve.MOVETO] + [Curve.CURVE4] * 3), facecolor="none", edgecolor=RUST, lw=.8, zorder=2))
    ax.add_patch(Circle(node, .035, color=RUST, zorder=4))
    ax.text(node[0], .17, r"Planetary temperature  $T$", ha="center", va="center", size=8.4)
    ax.plot([node[0]] * 2, [y - .10, 1.50], color=STEEL, lw=.9, ls=(0, (4, 2.5)))
    ax.text(node[0], 1.555, "no seeds cross", ha="center", va="center", size=7.8, color=INK)
    ax.text(xw, y + w + .24, "West", size=8.4, weight="bold"); ax.text(xw + .42, y + w + .24, "shade altered in 2,000 of 5,000 daisies", size=7.8)
    ax.text(xe, y + w + .24, "East", size=8.4, weight="bold"); ax.text(xe + .38, y + w + .24, "3,000 daisies", size=7.8)
    # B: temperature at the disturbance and one update later
    y0, h = .58, 1.26
    heading(fig, .02, y0 + h + .20, "B", "One update after the disturbance")
    B = axes(fig, .60, y0, 2.10, h)
    B.axhspan(TOPT - HALF, TOPT + HALF, color=PALE, lw=0, zorder=0); B.axhline(TOPT, lw=.7, color=STEEL, zorder=1)
    a = T["cycle46"]; jit = np.random.default_rng(0).uniform(-.36, .36, 200)
    for side, c in ((0, 0.), (1, 3.4)):
        lo, mid, hi = np.percentile(a[:, side, 0], [10, 50, 90])
        B.plot([c - .30, c + .30], [mid, mid], color=STEEL, lw=2.2, solid_capstyle="butt"); B.plot([c, c], [lo, hi], color=STEEL, lw=.9)
        B.scatter(c + 1 + jit, a[:, side, 1], s=3.4, color=TEAL, lw=0, alpha=.6, zorder=3)
        B.scatter(c + 2 + jit, a[:, side, 2], s=3.6, facecolor="none", edgecolor=RUST, marker="s", lw=.45, alpha=.7, zorder=3)
    B.set(xlim=(-.62, 6.02), ylim=(271, 319), yticks=[275, TOPT, 310], ylabel="Temperature (K)", xticks=[1, 4.4])
    B.set_yticklabels(["275", "295.5", "310"]); B.set_xticklabels(["West darkened", "West lightened"]); B.tick_params(axis="x", length=0, pad=3)
    # C: how many of the 200 populations correct both disturbances
    heading(fig, 2.98, y0 + h + .20, "C", "Both corrected in one update")
    C = axes(fig, 3.44, y0, 1.84, h)
    t = np.arange(0, 47, 2) * 3; stages = [f"cycle{k:02d}" for k in range(0, 47, 2)]
    for k, c, m, ls in ((1, TEAL, "o", "-"), (2, RUST, "s", "--")):
        n = [met(T[s], k) for s in stages]; end = met(T["later"], k)
        C.plot(t, n, color=c, ls=ls, marker=m, ms=2.9, mfc=c if k == 1 else "white", mew=.8, lw=1.25, clip_on=False, zorder=4 - k)
        C.plot([138, 174], [n[-1], end], color=c, ls=(0, (1, 1.6)), lw=1.1, zorder=4 - k)
        C.plot([174], [end], marker=m, ms=3.6, color=c, mfc=c if k == 1 else "white", mew=.8, clip_on=False, zorder=5 - k)
    C.axvspan(138, 174, color="#EEF2F5", lw=0, zorder=0)
    C.text(156, 211, "steady", ha="center", va="center", size=7.6)
    C.set(xlim=(0, 174), ylim=(0, 203), xticks=[0, 69, 138, 174], yticks=[0, 100, 200], ylabel="Populations of 200", xlabel="Daisy lifetimes")
    C.grid(axis="y", lw=.55, color=GRID)
    from matplotlib.lines import Line2D
    key = [Line2D([], [], color=STEEL, lw=2.2), Line2D([], [], color=TEAL, marker="o", ms=4, lw=0), Line2D([], [], color=RUST, marker="s", mfc="white", ms=4, mew=.8, lw=0)]
    fig.legend(key, ["At the disturbance", "Actual temperature in the east", "Temperature with a gray west"], ncol=3, loc="lower center",
               bbox_to_anchor=(.5, .0), borderaxespad=0, handlelength=1.2, handletextpad=.4, columnspacing=1.2, fontsize=7.6, frameon=False)
    return fig
