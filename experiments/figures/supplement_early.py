"""Figures S1–S10 at print size. Run supplement_figures.py to render them."""
from importlib import import_module
import sys

sys.dont_write_bytecode = True
from article_figures import (ALBEDO, BLUE, COLUMN, DASH, FULL, GRAY, INK, LIGHT, LW, N, ORANGE, PALE, ROOT, THIN,
                  axes, check, colorbar, d, density, letter, mpl, np, pd, plt)

CODE = ROOT / "src/daisyworld"
EXPERIMENTS = ROOT / "experiments"
DATA = CODE / "data/gray"
NARROW, WIDE = .94 * COLUMN, .952 * FULL        # widths of S2 and S6, and of S4, S5 and S10
TEXTGRAY = "#5B636A"                            # gray that stays legible in small type, as in Figure 2D
DOTS, SHORT = (0, (1.2, 1.5)), (0, (3, 1.6))
OPEN = dict(mfc="white", mew=.7, clip_on=False)


def archived(folder, name):
    """Import the module that reads an archive. The study folders reuse module names, so each import starts clean."""
    path, known = sys.path[:], set(sys.modules)
    sys.path.insert(0, str(EXPERIMENTS / folder))
    try:
        return import_module(name)
    finally:
        sys.path[:] = path
        for key in set(sys.modules) - known:
            if str(ROOT) in str(getattr(sys.modules[key], "__file__", "")):
                del sys.modules[key]


def bands(ax, x, low, mid, high, color, alpha=.18, **line):
    ax.fill_between(x, low, high, color=color, lw=0, alpha=alpha, zorder=1)
    ax.plot(x, mid, color=color, **{"zorder": 3, **line})


def below(ax, inches, text):
    """Label shared by a row of panels, centered so many inches from the left edge of the figure."""
    box = ax.get_position()
    ax.set_xlabel(text, x=(inches / ax.figure.get_figwidth() - box.x0) / box.width)


def word(ax, x, y, text, color=INK, **kw):
    ax.text(x, y, text, **{"color": color, "size": 7, "linespacing": 1.12, **kw})


# ---- S1 ----
def temperature():
    folder = EXPERIMENTS / "temperature/data"
    x = np.genfromtxt(folder / "phase.csv", names=True, delimiter=",")
    runs = pd.read_csv(folder / "sensitivity.csv").merge(pd.read_csv(folder / "histories.csv").query("series == 'sine'"),
                                                         on=["signal", "seed"], validate="1:1")
    np.testing.assert_allclose(x["light"], d.L0 + .36 * np.sin(2 * np.pi * np.arange(30) / 30))
    phase, time = np.arange(31) % 30, np.arange(31) / 10          # the first reading repeats at the right edge
    fig = plt.figure(figsize=(COLUMN, 2.08))
    y, h = .40, 1.36
    A, B, C = axes(fig, .46, y, 1.40, h), axes(fig, 2.42, y, 1.40, h), axes(fig, 4.32, y, 1.08, h)
    for at, name in ((.02, "A"), (1.94, "B"), (3.92, "C")):
        letter(fig, at, 1.93, name)
    arms = (("thermal", BLUE, "-"), ("separate", ORANGE, DASH))
    for ax, field, fixed in ((A, "albedo", np.full(31, d.A0)), (B, "temperature", x["gray"][phase])):
        ax.axvline(1.5, color=LIGHT, lw=THIN, zorder=0)
        for t, name in ((.75, "Brighter"), (2.25, "Dimmer")):
            word(ax, t, 1.03, name, ha="center", va="bottom", transform=ax.get_xaxis_transform())
        for arm, color, ls in arms:
            bands(ax, time, *[x[f"{arm}_{field}_{q}"][phase] for q in (10, 50, 90)], color, ls=ls)
        ax.plot(time, fixed, color=GRAY, ls=DOTS, zorder=2)
        ax.set(xlim=(0, 3), xticks=[0, 1.5, 3], xticklabels=["0", "1.5", "3"])
    below(A, 2.14, "Time within a cycle (daisy lifetimes)")
    A.set(ylim=(.3, .8), yticks=[.3, .4, .5, .6, .7, .8], ylabel="Planetary albedo")
    word(A, .06, .775, "With\nfeedback", BLUE, va="top")
    word(A, .98, .325, "Without\nfeedback", ORANGE, ha="center")
    word(A, 2.98, .64, "Fixed\ngray", TEXTGRAY, ha="right")
    B.axhline(d.TOPT, color=GRAY, lw=THIN, zorder=0)
    B.set(ylim=(248, 352), yticks=[250, 275, 295.5, 320, 350], yticklabels=["250", "275", "295.5", "320", "350"],
          ylabel="Planetary temperature (K)")
    mid = {arm: x[f"{arm}_temperature_50"][[0, 15]] for arm, *_ in arms}
    check("medians at the rising and falling mean, without feedback", np.round(mid["separate"]), [337, 268])
    check("the same with feedback", np.round(mid["thermal"]), [309, 285])
    check("fixed gray at both crossings", np.round(x["gray"][[0, 15]], 6), [295.5, 295.5])
    gray = runs.fixed_rms.unique()
    check("populations, all reproducing at every update", [len(runs), int(runs.strict.sum())], [200, 200])
    check("error of fixed gray (K)", np.round(gray, 1), [15.2])
    pair = runs.pivot(index="seed", columns="signal", values=["rms", "median_sd"])
    check("above fixed gray without feedback, below it with", [int((pair.rms.separate > gray[0]).sum()), int((pair.rms.thermal < gray[0]).sum())], [100, 100])
    check("pairs more dispersed without feedback", int((pair.median_sd.separate > pair.median_sd.thermal).sum()), 100)
    check("medians of the SD without and with feedback", pair.median_sd[["separate", "thermal"]].median().round(2), [.31, .17])
    for (arm, color, _), mark in zip(arms, "os"):
        g = runs[runs.signal == arm]
        C.plot(g.median_sd, g.rms, mark, ms=2.4, color=color, mew=0, alpha=.45)
    C.axhline(gray[0], color=GRAY, lw=LW, ls=DOTS)
    word(C, .135, 28.2, "Without\nfeedback", ORANGE, va="center")
    word(C, .205, 11.5, "With feedback", BLUE, va="center")
    word(C, .365, 15.8, "Fixed gray", TEXTGRAY, ha="right")
    C.set(xlim=(.13, .37), xticks=[.15, .25, .35], ylim=(9, 32), yticks=[10, 15.2, 20, 25, 30], yticklabels=["10", "15.2", "20", "25", "30"],
          xlabel="SD of individual albedo", ylabel="RMS error (K)")
    return fig


# ---- S2 ----
def limits():
    fig = plt.figure(figsize=(NARROW, 3.16))
    with np.load(EXPERIMENTS / "controls/data/profiles.npz") as z:
        counts = {k: z[k].astype(int) for k in ("630_clip", "630_reflect", "504_clip", "504_reflect")}   # 16-bit counts in the file
    for i, (key, h) in enumerate(counts.items()):
        x, y = .48 + 2.13 * (i % 2), 1.78 - 1.38 * (i // 2)
        assert h.shape == (213, 100) and (h.sum(1) == N).all()
        percent = 100.0 * h.T / N
        print(f"    {'ABCD'[i]}: {(percent > 8.19).sum()} cells above 8.19%, {(percent > 12).sum()} above 12%")
        ax = axes(fig, x, y, 1.96, 1.08)
        letter(fig, x - (.46 if i % 2 == 0 else .13), y + 1.19, "ABCD"[i], f"{('50%', '40%')[i // 2]} amplitude, {('clipping', 'reflection')[i % 2]}")
        m = density(ax, percent, (-1.5, 637.5, 0, 1), 12)
        for t in (138, 498):
            ax.axvline(t, color=INK, lw=THIN, ls=DASH)
        ax.set(xlim=(0, 636), xticks=[0, 138, 318, 498, 636], **ALBEDO)
        if i % 2:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Individual albedo")
        if i < 2:
            ax.set_xticklabels([])
        elif i == 2:
            below(ax, (.48 + 4.57) / 2, "Time (daisy lifetimes)")
    colorbar(fig, (4.70, .40, .08, 2.46), m, [0, 1, 4, 9, 12])
    with np.load(DATA / "trajectories.npz") as z:
        adults = z["gradual_7_population"]
    end = counts["630_clip"][46]
    assert np.array_equal(np.histogram(adults, np.linspace(0, 1, 101))[0], end)
    check("A at lifetime 138: daisies in the last bin, light daisies", [end[-1], end[50:].sum()], [819, 3592])
    check("A at lifetime 138: perfect reflectors", int((adults == 1).sum()), 349)
    runs = pd.read_csv(EXPERIMENTS / "controls/data/bounds.csv").query("seed == 7 and hi == 1")
    for key, h in counts.items():                                          # each panel against the table of its own run
        run, = runs[np.isclose(runs.amplitude, int(key[:3]) / 1000) & (runs["mode"] == key[4:])].itertuples()
        assert (h[46, -1], h[46, 50:].sum()) == (run.top_bin, run.high_count)
        if key == "504_clip":
            check("C at lifetime 138: perfect reflectors", run.at_high, 42)
    check("A at lifetime 138: planetary albedo (%)", round(100 * adults.mean()), 51)
    return fig


# ---- S3 ----
def response():
    fig = plt.figure(figsize=(FULL, 4.16))
    with np.load(DATA / "trajectories.npz") as z:
        T, L = z["gradual_7_T"], z["gradual_7_L"]
    with np.load(DATA / "seasonal_groups.npz") as z:
        light, dark, pale = z["gradual_7"][:-1].T
    albedo = (1 - light) * dark + light * pale
    equilibrium = lambda a: (d.S * L * (1 - a) / d.SIGMA)**.25
    np.testing.assert_allclose(T, equilibrium(albedo), atol=2e-12, rtol=0)
    check("B: range of planetary albedo in the final 18 cycles", [round(albedo.min(), 2), round(albedo.max(), 2)], [.31, .78])
    x, first = np.arange(121) / 10, slice(121)
    A, B, C = axes(fig, .50, 3.34, 3.00, .66), axes(fig, .50, 2.10, 3.00, .90), axes(fig, .50, .40, 3.00, 1.36)
    D, E = axes(fig, 4.22, 2.36, 2.96, 1.64), axes(fig, 4.22, .40, 2.10, 1.36)
    for at, y, name in ((.02, 4.03, "A"), (.02, 3.05, "B"), (.02, 1.81, "C"), (3.74, 4.03, "D"), (3.74, 1.81, "E")):
        letter(fig, at, y, name)
    for ax, high in ((A, 1), (B, .84), (C, .85)):
        ax.vlines((3, 6, 9), 0, high, color=LIGHT, lw=THIN, zorder=-1, transform=ax.get_xaxis_transform())
        ax.set(xlim=(0, 12), xticks=[0, 3, 6, 9, 12])
        if ax is not C:
            ax.set_xticklabels([])
    A.plot(x, L[first], color=INK)
    A.set(ylim=(.5, 2.05), yticks=[.6, 1.2, 1.8], ylabel="Irradiance $L$")
    B.axhline(d.A0, color=GRAY, ls=DASH, zorder=1)
    B.plot(x, light[first], color=INK, ls=DOTS)
    B.plot(x, albedo[first], color=BLUE)
    B.set(ylim=(.14, .98), yticks=[.2, .5, .8], ylabel="Fraction")
    for at, name, color in ((.98, "Planetary albedo", BLUE), (4.35, "Light daisies", INK), (7.05, "Founding gray", TEXTGRAY)):
        word(B, at, .87, name, color)
    half = 1 / (2 * np.sqrt(d.K))
    C.axhspan(d.TOPT - half, d.TOPT + half, color=PALE, lw=0)
    C.axhline(d.TOPT, color=GRAY, lw=THIN)
    C.plot(x, equilibrium(d.A0)[first], color=GRAY, ls=DASH)
    C.plot(x, T[first], color=BLUE)
    C.set(ylim=(238, 346), yticks=[250, 270, 290, 310, 330], xlabel="Time at full amplitude (daisy lifetimes)", ylabel="Temperature (K)")
    word(C, 1.45, 337, "Fixed gray", TEXTGRAY, va="center"); word(C, 4.35, 337, "Living surface", BLUE, va="center")

    track = pd.read_csv(EXPERIMENTS / "controls/data/consequence.csv")
    track = track[track.signal.isin(["closed", "held", "return"])]
    assert len(track) == 83 * 3 * 2 * 11 and track[track.step <= 1].groupby(["seed", "sign", "step"]).fingerprint.nunique().eq(1).all()
    error = np.sqrt(((track["T"] - d.TOPT)**2).groupby([track.signal, track.seed, track.step]).mean()).unstack()
    for arm, color, ls, size, face, text, values in (
            ("held", ORANGE, "-", 3, "white", "without feedback", [9.1, 2.0, 5.0, 40.0]),
            ("return", INK, DOTS, 3.6, "white", "with feedback after two updates", [9.1, 2.0, 5.0, 1.9]),
            ("closed", BLUE, "-", 2.4, BLUE, "with feedback", [9.1, 2.0, 1.3, 1.9])):
        e = error.loc[arm].to_numpy()
        low, mid, high = np.percentile(e, [10, 50, 90], axis=0)[:, :10]
        check(f"D: medians at updates 0, 1, 2 and 9, {text}", mid[[0, 1, 2, 9]].round(1), values)
        check("D: populations, error at update ten below its initial value", [len(e), int((e[:, 10] < e[:, 0]).sum())], [83, 0 if arm == "held" else 83])
        bands(D, range(10), low, mid, high, color, ls=ls, marker="o", ms=size, mfc=face, mew=.7)
    wide = track.pivot(index=["signal", "seed", "sign"], columns="step", values=["T", "A"])
    first_step = (wide.loc["closed"].T.xs(1, level="step") - wide.loc["closed"].T.xs(0, level="step")).T.groupby("sign").median()
    check("D: median change in the first update, dim and bright, T (K) and albedo (points)",
          [*first_step["T"].round(1), *(100 * first_step["A"]).round(1)], [8.4, -5.7, -4.5, 2.7])
    held, e = (wide.loc["held"]["T"] - d.TOPT).abs(), error.loc["held"]
    check("D: withheld, trials in band at updates 2 and 9, populations with half the error at 2",
          [int((held[2] < half).sum()), int((held[9] < half).sum()), int((e[2] <= e[0] / 2).sum())], [166, 0, 9])
    check("D: withheld, median errors at updates 9 and 10", e[[9, 10]].median().round(1), [40.0, 43.8])
    word(D, 5.55, 28, "Feedback withheld", ORANGE, ha="right")
    word(D, 9.2, 7.6, "Restored after two updates", INK, ha="right"); word(D, 9.2, 3.9, "Feedback intact", BLUE, ha="right")
    D.set(xlim=(-.25, 9.25), ylim=(-1.5, 44), xticks=range(10), yticks=[0, 10, 20, 30, 40], xlabel="Updates after the change in light", ylabel="RMS error (K)")

    trials = pd.read_csv(EXPERIMENTS / "local_cooling/data/steps.csv")
    size = trials.groupby(["seed", "pairing"]).size().unstack()
    assert len(size) == 83 and (size[["original", "random", "reversed"]] == [1, 24, 1]).all().all()
    scores = trials.groupby(["seed", "pairing"])[["initial", "after_one", "after_two"]].median().groupby("pairing").median()
    for arm, color, ls, face, values in (("reversed", ORANGE, "-", "white", [9.1, 14.6, 20.3]), ("random", GRAY, DASH, "white", [9.1, 9.1, 9.1]),
                                         ("original", BLUE, "-", BLUE, [9.1, 2.0, 1.3])):
        mid = scores.loc[arm].to_numpy()
        check(f"E: medians, {arm} pairing", mid.round(1), values)
        E.plot(mid, "o", ls=ls, color=color, ms=3, mfc=face, mew=.7)
        word(E, 2.10, mid[2], f"{arm.capitalize()}, {mid[2]:.1f}", TEXTGRAY if color == GRAY else color, va="center")
    E.set(xlim=(-.06, 2.04), ylim=(-.7, 22), xticks=[0, 1, 2], yticks=[0, 5, 10, 15, 20], xlabel="Updates after the change in light", ylabel="RMS error (K)")
    return fig


# ---- S4 and S5 ----
def mutation_axis(ax, name, labels=True):
    getattr(ax, f"set_{name}ticks")(np.log10([.001, .01, .1, .2]), ["0.001", "0.01", "0.1", "0.2"] if labels else [])


def mutation_profiles():
    study, folder = archived("modifier", "confirm_hybrid"), EXPERIMENTS / "modifier"
    fig = plt.figure(figsize=(WIDE, 2.72))
    with np.load(folder / "final_profiles.npz") as z:
        waves, percent = z["waves"], {k: 100 * z[k].astype(int) / N for k in ("sizes", "shades")}
    runs = pd.read_csv(folder / "confirm_hybrid.csv")
    check("populations with two sustained peaks in m, A to C", [int((runs[runs.wave == s].both >= .9).sum()) for s in study.SIGNALS], [24, 24, 0])
    check("amplitude of the slow cycle in B (% of mean)", round(25 * np.sqrt(2), 1), 35.4)
    for j, (wave, title) in enumerate(zip(study.SIGNALS, ("Fast and slow cycles, 25% each", "Slow cycle, 35.4%", "Slow cycle, 50%"))):
        x = .50 + 2.22 * j
        letter(fig, x - (.48 if j == 0 else .16), 2.58, "ABC"[j], title)
        for key, edges, y, top in (("sizes", np.log10(study.SIZE_EDGES), 1.62, 44), ("shades", study.SHADE_EDGES, .40, 26.4)):
            ax = axes(fig, x, y, 1.86, .86)
            p = percent[key][waves == wave]
            assert len(p) == len(study.FRESH) == 24 and np.allclose(p.sum(1), 100) and p.max() < top
            for row in p:
                ax.stairs(row, edges, color="#B9C0C6", lw=.4, baseline=None)
            ax.stairs(p.mean(0), edges, color=BLUE, lw=1.2, baseline=None)
            ax.set(xlim=edges[[0, -1]], ylim=(0, top), yticks=[0, 20, 40] if key == "sizes" else [0, 12, 24])
            if key == "sizes":
                mutation_axis(ax, "x")
                ax.tick_params(axis="x", pad=4)
            else:
                ax.set(xticks=ALBEDO["yticks"], xticklabels=ALBEDO["yticklabels"])
            if j == 0:
                ax.set_ylabel("Daisies (%)")
            else:
                ax.set_yticklabels([])
            if j == 1:
                ax.set_xlabel("Mutation size $m$ (log scale)" if key == "sizes" else "Individual albedo $a$")
    return fig


def mutation_shade():
    study, bins = archived("modifier", "split_course"), np.linspace(0, 1, 41)
    study.check(study.HERE / "split_course.npz")                            # counts, founders and the eight saved populations
    size, cut, p = np.log10(study.EDGES), study.four_detail.CUT, study.p
    ends = size[0], size[-1]
    check("C, D: size that separates the groups", cut, .02)
    fig = plt.figure(figsize=(WIDE, 6.44))
    with np.load(study.HERE / "split_course.npz") as z:
        course = {k: 100 * z[k].astype(int) / N for k in study.CASES}
    for i, (key, title) in enumerate(zip(study.CASES, ("Fast 25%, slow 25%", "Fast 40%, slow 11%"))):
        x, y = .52 + 2.83 * i, 4.82
        letter(fig, x - (.50 if i == 0 else .14), 6.31, "AB"[i], title)
        ax, side = axes(fig, x, y, 1.92, 1.40), axes(fig, x + 2.14, y, .42, 1.40)
        m = density(ax, course[key].T, (0, 1200, *ends), 25)
        ax.axvline(p.RISE / study.LIFE, color=INK, lw=THIN, ls=DASH)
        ax.set(xlim=(0, 1200), xticks=[0, 360, 1200], xticklabels=["0", "360", "1,200"], xlabel="Time (daisy lifetimes)")
        mutation_axis(ax, "y", labels=i == 0)
        mean = course[key][-180:].mean(0)
        assert mean.max() < 25
        side.stairs(mean, size, orientation="horizontal", fill=True, color=GRAY, lw=0)
        side.set(xlim=(0, 25), ylim=ends, xticks=[0, 25], yticks=[], xlabel="Daisies (%)")
        if i == 0:
            ax.set_ylabel("Mutation size $m$")
    colorbar(fig, (6.27, 4.82, .08, 1.40), m, [0, 1, 4, 9, 16, 25])
    w, gap = 1.29, .13
    for i, base in enumerate((2.44, .40)):
        letter(fig, .02, base + 1.81, "CD"[i], f"Population {'AB'[i]} in the final 20-lifetime cycle")
        if i == 0:
            for at, name, color in ((3.68, r"Small mutation size ($m\leq0.02$)", BLUE), (5.25, r"Large ($m>0.02$)", ORANGE)):
                fig.text(at / WIDE, (base + 1.81) / 6.44, name, color=color, size=7)
        for j, ((a, m), t) in enumerate(zip(study.adults(i), study.DATES, strict=True)):
            x = .52 + j * (w + gap)
            ax, top = axes(fig, x, base, w, 1.16), axes(fig, x, base + 1.22, w, .36)
            for group, color in ((m > cut, ORANGE), (m <= cut, BLUE)):
                share = 100 * np.histogram(a[group], bins)[0] / group.sum()
                assert np.isclose(share.sum(), 100) and share.max() <= 30
                top.stairs(share, bins, color=color, lw=.8, baseline=None, clip_on=False)
            top.set(xlim=(0, 1), ylim=(0, 30), xticks=[], yticks=[30], yticklabels=["30%"] if j == 0 else [])
            # A float32 copy of the largest allowed m rounds just above 0.2.
            joint = 100 * np.histogram2d(np.clip(m, p.LOW, p.HIGH), a, bins=(study.EDGES, bins))[0] / N
            assert np.isclose(joint.sum(), 100)
            m2 = density(ax, joint, (0, 1, *ends), 2)
            ax.axhline(np.log10(cut), color=INK, lw=THIN, ls=DASH)
            ax.set(xlim=(0, 1), xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"] if i else [])
            mutation_axis(ax, "y", labels=j == 0)
            fig.text((x + w / 2) / WIDE, (base + 1.62) / 6.44, f"{('Rising', 'Peak', 'Falling', 'Trough')[j]} ({t // study.LIFE:,})", ha="center", size=7)
            if j == 0:
                ax.set_ylabel("Mutation size $m$")
                if i:
                    below(ax, .52 + 2 * w + 1.5 * gap, "Individual albedo $a$")
        colorbar(fig, (6.27, base, .08, 1.16), m2, [0, .25, 1, 2])
        fig.axes[-1].set_yticklabels(["0", "0.25", "1", "2"])
    return fig


# ---- S6 ----
def growth():
    with np.load(CODE / "results/gray/profiles.npz") as z:
        grid, values, windows = z["grid"], z["values"], list(z["windows"])
    assert values.shape == (108, 3, 1001)
    rows = pd.read_csv(CODE / "results/gray/growth.csv").query("half_width == .25")
    shades = d.A0 + np.array([-.25, 0, .25])
    fig = plt.figure(figsize=(NARROW, 2.30))
    ax = axes(fig, .58, .40, 4.44, 1.70)
    ax.axhline(0, color=GRAY, lw=THIN, zorder=0)
    ax.vlines(shades, 0, 1, color=LIGHT, lw=THIN, zorder=0, transform=ax.get_xaxis_transform())
    for x, name in zip(shades, ("$A_0-0.25$", "founding gray $A_0$", "$A_0+0.25$")):
        word(ax, x, 1.03, name, ha="center", va="bottom", transform=ax.get_xaxis_transform())
    for name, color, ls, mark, size in (("early", INK, DASH, "s", 3.6), ("constant", ORANGE, "-", "^", 4.4), ("seasonal", BLUE, "-", "o", 4)):
        v = values[:, windows.index(name)]
        bands(ax, grid, np.quantile(v, .25, axis=0), v.mean(0), np.quantile(v, .75, axis=0), color, alpha=.15, ls=ls)
        g = rows[rows.period == name]
        assert len(g) == 108
        points = g[["dark", "gray", "light"]].mean().to_numpy()
        curve = np.stack([np.interp(shades, grid, one) for one in v]).mean(0)
        assert np.abs(points - curve).max() < 2e-6, "the symbols leave the curves"
        ax.plot(shades, points, mark, color=color, ms=size, mec="white", mew=.5, zorder=5)
    g = rows[rows.period == "seasonal"]
    check("final 18 cycles: parts of gray minus the mean of the two shades", [round(g[c].mean(), 5) for c in ("unclipped_gap", "clipped_gap")], [.00815, -.01634])
    word(ax, .015, .0125, "Full amplitude", BLUE); word(ax, .366, .0165, "Steady irradiance", ORANGE, ha="right")
    word(ax, .185, -.0405, "First three periods")
    ax.set(xlim=(0, 1), ylim=(-.062, .022), xticks=[0, .2, .4, .6, .8, 1], xticklabels=["0", "0.2", "0.4", "0.6", "0.8", "1"],
           yticks=[-.06, -.04, -.02, 0, .02], yticklabels=["−0.06", "−0.04", "−0.02", "0", "0.02"],
           xlabel="Albedo of a rare shade", ylabel="Mean log multiplier")
    return fig


# ---- S7 ----
def separation():
    with np.load(CODE / "inputs/figure_samples.npz") as z:
        time, two, kept, factor, one, long = [z[k] for k in ("time", "two_peaks", "retained", "separation", "one", "eighteen")]
    time, factor = time / 10, 100 * factor
    at = lambda x, v: int(np.flatnonzero(np.isclose(x, v))[0])
    check("A: observations, first and last (lifetimes)", [len(time), time[0], time[-1]], [34, .3, 180])
    check("A: two peaks and survivors after 0.3, 48 and 90 lifetimes", [[int(two[at(time, t)]), int(kept[at(time, t)])] for t in (.3, 48, 90)],
          [[108, 106], [108, 53], [99, 4]])
    check("B: separations", len(factor), 22)
    check("B: survivors of 18 cycles at 100, 95, 90 and 87.5%", [int(long[at(factor, f)]) for f in (100, 95, 90, 87.5)], [89, 57, 2, 0])
    check("B: survivors of one cycle at 87.5%", int(one[at(factor, 87.5)]), 99)
    fig = plt.figure(figsize=(COLUMN, 2.02))
    A, B = axes(fig, .52, .40, 2.02, 1.44), axes(fig, 3.30, .40, 1.66, 1.44)
    letter(fig, .02, 1.88, "A"); letter(fig, 2.80, 1.88, "B")
    A.plot(time, two, "-o", color=GRAY, ms=3.2, markevery=[0, *range(3, len(time))], **OPEN)      # two early markers omitted, as before
    A.plot(time, kept, "-s", color=BLUE, ms=2.6, mew=0, markevery=[0, *range(3, len(time))], clip_on=False)
    B.plot(factor, one, "-o", color=INK, ms=3.2, **OPEN)
    B.plot(factor, long, "-s", color=BLUE, ms=2.6, mew=0, clip_on=False)
    word(A, 107, 78, "Two peaks", TEXTGRAY); word(A, 44, 40, "Completed\n18 cycles", BLUE, ha="right", va="center")
    word(B, 104, one[-1], "One cycle", va="center"); word(B, 104, long[-1], "18 cycles", BLUE, va="center")
    for ax in (A, B):
        ax.set(ylim=(-4, 112), yticks=[0, 27, 54, 81, 108], ylabel="Populations of 108" if ax is A else "Survivors of 108")
    A.set(xlim=(-3, 183), xticks=[0, 60, 120, 180], xlabel="Time at steady irradiance (lifetimes)")
    B.set(xlim=(-2, 102), xticks=[0, 25, 50, 75, 100], xlabel="Separation of shades retained (%)")
    return fig


# ---- S8 ----
def recovery():
    c = pd.read_csv(EXPERIMENTS / "recovery/data/course.csv")
    c = c[c.seed.between(7, 106)]                                          # the 100 pairs of the figure; the file also holds 100 new ones
    assert len(c) == 2 * 100 * 25 and not c.duplicated(["seed", "history", "wait"]).any()
    fig = plt.figure(figsize=(COLUMN, 1.96))
    A, B = axes(fig, .46, .40, 1.98, 1.40), axes(fig, 3.06, .40, 2.28, 1.40)
    letter(fig, .02, 1.84, "A"); letter(fig, 2.56, 1.84, "B")
    B.axvline(120, color=INK, lw=THIN, ls=DASH, zorder=0)
    edges, bins = np.linspace(0, 1, 31), [f"bin{i:02}" for i in range(30)]
    done = {}
    for arm, color, sd in (("control", ORANGE, .070), ("cycles", BLUE, .089)):
        g = c[c.history == arm]
        now = g[g.wait == 1200]
        counts = now[bins].to_numpy()
        check(f"A: {arm}, populations with two peaks or a rapid response", [len(now), int(now.split.sum()), int(now.rapid.sum())], [100, 0, 0])
        check("A: median SD of albedo", round(now.sd.median(), 3), sd)
        assert (counts.sum(1) == N).all()
        p = 100 * counts.mean(0) / N
        A.stairs(p, edges, fill=True, color=color, alpha=.22, lw=0)
        A.stairs(p, edges, color=color, lw=.8, baseline=None)
        done[arm] = 100 * (g.recorded_steps == 540).groupby(g.wait).mean()
        t = done[arm].index / 10
        B.plot(t, done[arm], "-o", color=color, ms=3, **OPEN)
        B.plot(120, done[arm][1200], "o", color=color, ms=4.4, mew=0, zorder=6)
    check("B: completed after 120 lifetimes, exposed and control", [done["cycles"][1200], done["control"][1200]], [56, 13])
    check("B: the same after 360 lifetimes", [done["cycles"][3600], done["control"][3600]], [8, 15])
    word(A, .43, 9.6, "Previous\ncycles", BLUE, ha="right"); word(A, .73, 14.6, "No previous\ncycles", ORANGE)
    word(B, 150, 62, "Previous cycles", BLUE); word(B, 358, 21, "No previous cycles", ORANGE, ha="right")
    A.set(xlim=(0, 1), ylim=(0, 20), xticks=ALBEDO["yticks"], xticklabels=ALBEDO["yticklabels"], yticks=range(0, 21, 5),
          xlabel="Individual albedo", ylabel="Daisies (%)")
    B.set(xlim=(0, 360), ylim=(0, 103), xticks=range(0, 361, 60), yticks=range(0, 101, 25),
          xlabel="Time at steady irradiance (daisy lifetimes)", ylabel="Completed 18 cycles (%)")
    return fig


# ---- S9 ----
def deadlines():
    raw = pd.read_csv(EXPERIMENTS / "learning/data/matched.csv.gz").query("seed >= 107")
    use = raw[raw.groupby("seed").prep.transform("min") == 3]
    steps = [f"step{i}" for i in range(10)]
    early, late = [use[use.lifetime == t].set_index("seed")[steps] for t in (78, 138)]
    check("histories tested at both dates", [len(early), len(late)], [851, 851])
    check("medians after two updates, cycles 26 and 46", [round(g.step2.median(), 2) for g in (early, late)], [4.15, 1.56])
    check("medians after nine updates, cycles 26 and 46", [round(g.step9.median(), 2) for g in (early, late)], [.64, 1.81])
    check("later error smaller after two updates, larger after nine", [int((late.step2 < early.step2).sum()), int((late.step9 > early.step9).sum())], [851, 851])
    fig = plt.figure(figsize=(COLUMN, 2.02))
    A, B = axes(fig, .46, .40, 2.36, 1.44), axes(fig, 3.46, .40, 1.92, 1.44)
    letter(fig, .02, 1.88, "A"); letter(fig, 2.98, 1.88, "B")
    B.axhline(0, color=GRAY, lw=THIN, ls=DASH, zorder=0)
    for life, color, face, shift in ((78, GRAY, "white", -.12), (138, BLUE, BLUE, .12)):
        g = use[use.lifetime == life]
        bands(A, range(10), *g[steps].quantile([.1, .5, .9]).to_numpy(), color, marker="o", ms=3, mfc=face, mew=.7)
        low, mid, high = g[["dim_bias", "steady_bias", "bright_bias"]].quantile([.1, .5, .9]).to_numpy()
        B.vlines(np.arange(3) + shift, low, high, color=color, lw=1.4)
        B.plot(np.arange(3) + shift, mid, "o", color=color, ms=4, mfc=face, mew=.8)
    word(A, 2.3, 4.9, "After 26 cycles", TEXTGRAY); word(A, 9.1, 2.35, "After 46 cycles", BLUE, ha="right")
    A.set(xlim=(-.2, 9.2), ylim=(0, 10), xticks=range(10), yticks=range(0, 11, 2), xlabel="Updates after the change in light", ylabel="RMS error (K)")
    B.set(xlim=(-.5, 2.5), ylim=(-3, .3), xticks=[0, 1, 2], xticklabels=["Dimmer", "Unchanged", "Brighter"], yticks=[-3, -2, -1, 0],
          yticklabels=["−3", "−2", "−1", "0"], xlabel="Light during the test", ylabel="Mean deviation from $T_{\\ast}$ (K)")
    return fig


# ---- S10 ----
def training():
    study = archived("training", "analysis")
    arms, edges, steps, seed, errors = study.ARMS, study.EDGES, study.STEPS, study.SEEDS[0], study.ERRORS   # first of the 48 comparisons
    data = study.load()                                                           # stops unless all 432 populations are complete
    table = pd.read_csv(EXPERIMENTS / "training/data/summary.csv").set_index(["history", "seed", "matched"])
    chi = table.chi.unstack("history")
    ratio = {m: chi.xs(m, level="matched") for m in (0, 1)}
    check("histories, populations, smallest scale factor", [len(arms), len(data), round(min(v[2] for v in data.values()), 3)], [9, 432, .885])
    check("median sensitivity E/D matched and original, F/D matched",
          [round((ratio[m][a] / ratio[m]["smooth"]).median(), 2) for m, a in ((1, "alternating"), (0, "alternating"), (1, "strong"))], [9.55, 8.47, 5.54])
    names = ("Steady light", "Random fluctuations", "Slow cycle, 24%", "Smooth cycle, 24%", "Reordered, 24%", "Smooth cycle, 40%",
             "Two periods together", "Three levels", "Five levels")
    height, pitch = 6.86, .70
    fig = plt.figure(figsize=(WIDE, height))
    columns = ((.46, 2.10), (3.02, 1.60), (5.12, 1.72))
    for (x, w), head in zip(columns, ("Irradiance, deviation from $L_0$ (%)", "Daisies (%)", "Expected change in albedo (pp)")):
        fig.text((x + w / 2) / WIDE, (height - .13) / height, head, ha="center")
    for i, (arm, name) in enumerate(zip(arms, names, strict=True)):
        y, last = height - .82 - pitch * i, i == len(arms) - 1
        light, hist, act = [axes(fig, x, y, w, .42) for x, w in columns]
        letter(fig, .02, y + .46, chr(65 + i))
        light.set_title(name, loc="left", fontsize=7.5, pad=3)
        a = data[arm, seed][1]                                              # mean matched to A0
        wave = 100 * (study.irradiance(arm, seed)[steps - 180:steps] / d.L0 - 1)
        light.axhline(0, color=LIGHT, lw=THIN, zorder=0)
        light.plot(np.arange(-180, 0) / 10, wave, color=INK, lw=.6 if arm == "alternating" else .8)
        light.set(xlim=(-18, 0), ylim=(-44, 44), xticks=[-18, -9, 0], xticklabels=["−18", "−9", "0"], yticks=[-40, 40], yticklabels=["−40", "40"])
        percent = 100 * np.histogram(a, bins=edges)[0] / N
        hist.stairs(percent, edges, fill=True, color=GRAY, lw=0)
        hist.axvline(d.A0, color=INK, lw=THIN, ls=DASH)
        hist.set(xlim=(0, 1), ylim=(0, 36), xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"], yticks=[0, 30])
        m, row, curve = study.moments(a), table.loc[(arm, seed, 1)], 100 * study.response(a)
        assert np.abs(wave).max() < 44 and percent.max() < 36 and np.abs(curve).max() < 4.5
        assert np.allclose([m["sd"], m["chi"], m["bias"]], [row.sd, row.chi, row.bias], rtol=0, atol=1e-12)
        hist.set_title(f"SD {m['sd']:.3f}", loc="right", fontsize=7, pad=3)
        act.set_title(f"Slope {100 * m['chi']:.3f} pp/K", loc="right", fontsize=7, pad=3)
        act.axhline(0, color=LIGHT, lw=THIN, zorder=0); act.axvline(0, color=LIGHT, lw=THIN, zorder=0)
        if arm in ("steady", "noise", "slow", "smooth", "combined"):
            act.plot(errors, 5 * curve, color=GRAY, lw=.8, ls=SHORT)
            word(act, 8, 5 * curve[80] + .5, "×5", TEXTGRAY, ha="right", va="bottom")
        act.plot(errors, curve, color=BLUE)
        act.set(xlim=(-12, 12), ylim=(-4.5, 4.5), xticks=[-12, 0, 12], xticklabels=["−12", "0", "12"], yticks=[-4, 4], yticklabels=["−4", "4"])
        if arm == "alternating":
            assert abs(curve[len(curve) // 2] - 100 * m["bias"]) < 1e-12
            act.plot(0, 100 * m["bias"], "o", color=BLUE, ms=3.6, mec="white", mew=.5, zorder=5)
            word(act, -.7, 1.0, f"+{100 * m['bias']:.3f} pp", ha="right", va="bottom")
        for ax, label in zip((light, hist, act), ("Time (daisy lifetimes)", "Individual albedo", "$T-T_{\\ast}$ (K)")):
            if last:
                ax.set_xlabel(label)
            else:
                ax.set_xticklabels([])
    return fig


# name -> function, printed width, printed height of the present figure (inches)
FIGURES = dict(temperature=(temperature, COLUMN, 2.26), limits=(limits, NARROW, 3.51), response=(response, FULL, 5.30),
               mutation_profiles=(mutation_profiles, WIDE, 3.05), mutation_shade=(mutation_shade, WIDE, 7.64), growth=(growth, NARROW, 2.74),
               separation=(separation, COLUMN, 2.77), recovery=(recovery, COLUMN, 2.26), deadlines=(deadlines, COLUMN, 2.62),
               training=(training, WIDE, 8.07))
