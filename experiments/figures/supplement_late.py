"""Figures S11–S20 and the panels of Table S20 at print size. Run supplement_figures.py to render them."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True             # leave no cache in the folders it imports from
from article_figures import (ALBEDO, BLUE, COLUMN, DASH, FULL, GRAY, INK, LIFE, LIGHT, LW, N, ORANGE, PALE, ROOT, THIN,
                  arrow, axes, check, d, daisy, density, letter, line, np, pd, plt)
from matplotlib.patches import Rectangle

EXPERIMENTS = ROOT / "experiments"
DATA = ROOT / "src/daisyworld/data/gray"
import binary
from supplement_early import archived

excursions = archived("levels", "excursions")
extend = archived("disconnection", "extend")
measure = archived("plateaus", "measure")
within_hold = archived("training", "within_hold")

DOTS = (0, (1.2, 1.5))
WORD = "#5B636A"                           # gray for words, darker than the gray of the lines
BAND = binary.BAND                         # half-width of the temperature band, 8.75 K
THIRDS = dict(xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"])
temperature = lambda albedo, light: (d.S * light * (1 - albedo) / d.SIGMA)**.25


def note(fig, x, y, text, **kw):
    """Text placed in inches from the lower left corner."""
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, text, **{"size": 7.5, **kw})


def on(color="white"):
    """Clear ground behind a label that sits on a guide line."""
    return dict(facecolor=color, edgecolor="none", pad=.8)


def rule(fig, x0, x1, y, lw=THIN):
    W, H = fig.get_size_inches()
    fig.add_artist(plt.Line2D([x0 / W, x1 / W], [y / H] * 2, color=INK, lw=lw))


# ---- Figure S11 ----
def tasks():
    folder = EXPERIMENTS / "training/data"
    scores, phases = pd.read_csv(folder / "tasks.csv"), pd.read_csv(folder / "within_hold.csv")
    within_hold.verify(phases, scores)
    order = dict(steady="Steady light", noise="Random fluctuations", slow="Slow cycle, ±24%", smooth="Smooth cycle, ±24%",
                 alternating="Reordered, ±24%", strong="Smooth cycle, ±40%", combined="Two periods together",
                 levels3="Three levels", levels5="Five levels")
    tests = dict(mean="Mean", held="Step", eight="8", four="4", two="2", one="1", shuffled="Shuffled")
    full = scores[scores.matched == 1].pivot(index=["history", "seed"], columns="task", values="rms")[list(tests)]
    assert full.shape == (9 * 48, 7) and not full.isna().any().any()
    table = full.groupby("history").median().loc[list(order)]
    fixed = np.sqrt(np.mean((temperature(d.A0, d.L0 * np.array([.88, 1.12])) - d.TOPT)**2))
    check("A: fixed gray (K)", round(fixed, 2), 8.90)
    every = [scores[scores.matched == m].pivot(index="seed", columns=["task", "history"], values="rms") for m in (1, 0)]
    check("A: sets of 48 in which E is smallest at eight and largest at four, matched and unmatched",
          [[int((e["eight"].idxmin(axis=1) == "alternating").sum()), int((e["four"].idxmax(axis=1) == "alternating").sum())] for e in every], [[48, 48]] * 2)
    check("A: populations closer than fixed gray at 4, 2 and 1 updates", (full[["four", "two", "one"]] <= fixed).sum(), [0, 0, 0])

    W, H = .952 * FULL, 4.62
    fig = plt.figure(figsize=(W, H))
    letter(fig, .02, H - .13, "A", "RMS temperature error (K)")
    left, right, top, step = .19, W - .04, H - .74, .178
    xs = [2.34, 2.98, 3.68, 4.26, 4.84, 5.42, 6.32]
    note(fig, (xs[2] + xs[5]) / 2, top + .29, "Updates at each light level", ha="center")
    rule(fig, xs[2] - .2, xs[5] + .2, top + .235)
    note(fig, left, top + .08, "Prior exposure")
    for x, word in zip(xs, tests.values()):
        note(fig, x, top + .08, word, ha="center")
    for i, (key, name) in enumerate(order.items()):
        y, c = top - .15 - step * i, {"smooth": BLUE, "alternating": ORANGE}.get(key, INK)
        note(fig, left, y, "ABCDEFGHI"[i], color=c); note(fig, left + .17, y, name, color=c)
        for j, x in enumerate(xs):
            if key == "alternating" and j in (2, 3):
                fig.add_artist(Rectangle(((x - .24) / W, (y - .047) / H), .48 / W, step / H, transform=fig.transFigure, facecolor="#DDE1E4", lw=0, zorder=-1))
            note(fig, x, y, f"{table.iloc[i, j]:.2f}", ha="center")
    last = top - .15 - step * 9 - .06
    note(fig, left, last, "Fixed gray")
    for j, x in enumerate(xs):
        note(fig, x, last, f"{fixed if j else 0:.2f}", ha="center")
    for y, lw in ((top + .47, .8), (top, THIN), (last + .145, THIN), (last - .07, .8)):
        rule(fig, left, right, y, lw)

    unit, h, y0 = .515, 1.14, .38                                          # the same width per update in B and C
    for x, key, n, name, title in ((.52, "four", 4, "B", "Four updates per level"), (.52 + 3.6 * unit + .42, "eight", 8, "C", "Eight updates per level")):
        letter(fig, x - (.50 if n == 4 else .22), y0 + h + .09, name, title)
        ax = axes(fig, x, y0, (n - .4) * unit, h)
        ax.axhline(fixed, color=GRAY, lw=.8, ls=DASH)
        med = phases[phases.task == key].groupby(["history", "elapsed"]).rms.median().unstack()
        assert med.shape == (2, n)
        ax.plot(med.loc["alternating"], "-o", color=ORANGE, ms=3.4, mfc="white", mew=.8, clip_on=False)
        ax.plot(med.loc["smooth"], "-o", color=BLUE, ms=2.8, mew=0, clip_on=False)
        ax.set(xlim=(-.3, n - .7), ylim=(0, 20), xticks=range(n), yticks=[0, 5, 10, 15, 20], xlabel="Updates since the light switched")
        if n == 4:
            ax.set_ylabel("RMS error (K)")
            check("B: at the switch and at the last reading, E then D", med.loc[["alternating", "smooth"], [0, 3]].round(1), [[17.3, 1.8], [9.6, 8.6]])
        else:
            ax.set_yticklabels([])
            ax.text(7.28, 9.35, "Fixed gray", color=WORD, size=7, ha="right", va="bottom")
            ax.text(7.28, 6.2, "D, smooth cycle", color=BLUE, size=7, ha="right", va="center")
            ax.text(7.28, 2.9, "E, reordered cycle", color=ORANGE, size=7, ha="right", va="center")
    return fig


# ---- Figure S12 ----
def reconstruction():
    with np.load(DATA / "binary.npz") as z:
        part = slice(9, 19)                                                # intervals 10 to 19
        A, T, word = z["gradual_7_A"][part], z["gradual_7_T"][part], z["gradual_7_bits"][part].astype(int)
    fixed = temperature(d.A0, np.where(word, binary.HIGH, binary.LOW))
    check("B: albedo at the end of intervals 12 to 14", A[2:5, -1].round(2), [.68, .57, .69])
    check("A: the bits of those intervals", word[2:5], [1, 0, 1])
    check("B: the side of founding gray gives every bit", (A[:, -1] > d.A0).astype(int), word)
    check("C: final readings in band, of ten", int((abs(T[:, -1] - d.TOPT) <= BAND).sum()), 10)
    check("C: fixed gray in dim and bright light (K)", np.unique(fixed.round(1)), [284.3, 305.5])
    fig = plt.figure(figsize=(COLUMN, 3.32))
    a, b, c = axes(fig, .62, 2.56, 4.72, .48), axes(fig, .62, 1.68, 4.72, .66), axes(fig, .62, .40, 4.72, 1.08)
    for y, name in ((3.18, "A"), (2.40, "B"), (1.54, "C")):
        letter(fig, .02, y, name)
    x, edges, end = np.arange(100), 10 * np.arange(11) - .5, np.arange(9, 100, 10)
    for ax in (a, b, c):
        ax.set_xlim(-.5, 99.5)
        ax.vlines(edges[1:-1], 0, 1, color=LIGHT, lw=THIN, zorder=0, transform=ax.get_xaxis_transform())
        if ax is not c:
            ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    a.stairs(word, edges, baseline=None, color=INK, lw=LW)
    a.set(ylim=(-.25, 1.25), yticks=[0, 1], yticklabels=["Dim", "Bright"], ylabel="Irradiance")
    for j, bit in enumerate(word):
        a.text(10 * j + 4.5, 1.36, bit, ha="center", va="bottom")
    b.axhline(d.A0, color=GRAY, lw=.8, ls=DASH)
    b.plot(x, A.ravel(), color=BLUE); b.plot(end, A[:, -1], "o", color=BLUE, ms=3.6, mew=0, clip_on=False)
    b.set(ylim=(.549, .712), yticks=[.56, .63, .70], yticklabels=["0.56", "0.63", "0.70"], ylabel="Albedo")
    c.axhspan(d.TOPT - BAND, d.TOPT + BAND, color=PALE, lw=0, zorder=-2)
    c.stairs(fixed, edges, baseline=None, color=GRAY, lw=.9, ls=DASH)
    c.plot(x, T.ravel(), color=BLUE); c.plot(end, T[:, -1], "o", color=BLUE, ms=3.6, mew=0, clip_on=False)
    c.text(49.5, 307.5, "Fixed gray", color=WORD, size=7, ha="center", va="bottom", bbox=on())
    c.text(69.5, 297.6, "Living planet", color=BLUE, size=7, ha="center", va="bottom", bbox=on(PALE))
    c.set(ylim=(269, 322), yticks=[275, 295, 315], ylabel="Temperature (K)", xticks=4.5 + 10 * np.arange(10), xticklabels=np.arange(10, 20), xlabel="Interval")
    c.tick_params(axis="x", length=0)
    fig.align_ylabels([a, b, c])
    return fig


# ---- Figure S13 ----
def regulator():
    fig = plt.figure(figsize=(COLUMN, 1.16))
    ax = axes(fig, 0, 0, COLUMN, 1.16, bare=True)
    w, y0, y1 = 1.72, .05, 1.11
    for x, rows in ((.05, (r"World of the surface $W$", r"Stellar irradiance $SL_t$", "Radiative equilibrium", r"$\sigma T_t^4 = SL_t(1-A_t)$")),
                    (COLUMN - .05 - w, (r"Living surface $R$", "Daisies compete for sites", r"Growth depends on $T_i$", r"Replacement sets $A_{t+1}$"))):
        ax.add_patch(Rectangle((x, y0), w, y1 - y0, facecolor="none", edgecolor=GRAY, lw=.7))
        ax.plot([x, x + w], [.83, .83], color=GRAY, lw=.5)
        for y, text in zip((.97, .69, .47, .22), rows):
            ax.text(x + w / 2, y, text, ha="center", va="center")
    left, right = .05 + w + .05, COLUMN - .10 - w
    arrow(ax, (right, .79), (left, .79)); arrow(ax, (left, .37), (right, .37))
    ax.text(COLUMN / 2, .85, r"Action: albedo $A_t$", ha="center", va="bottom")
    ax.text(COLUMN / 2, .31, r"Feedback: temperature $T_t$", ha="center", va="top")
    return fig


# ---- Figure S14 ----
def levels():
    folder = excursions.HERE / "data"
    runs = pd.read_csv(folder / "confirm.csv").query("move == 2 and hold == 3 and spread == 1.54")
    groups = runs.groupby("levels")
    check("uninterrupted runs at 2 to 5 levels", groups.continuous.sum(), [48] * 4)
    check("runs whose usual group count matches", (runs.usual40 == runs.levels).groupby(runs.levels).sum(), [48, 48, 0, 0])
    check("levels identified of 6,912", groups.identified.sum(), [6912, 4833, 3819, 3024])
    fig = plt.figure(figsize=(COLUMN, 2.22))
    x0, w, gap, length = .52, .985, .13, 120
    with np.load(folder / "confirm-1.npz") as z:
        for i, row in enumerate(runs[runs.seed == 1001].itertuples()):
            x = x0 + i * (w + gap)
            light, _ = excursions.schedule(row.levels, row.move, row.hold, row.spread, row.seed)
            hist = z[f"{row.Index}_hist"][-length:].astype(int)            # stored as 16-bit counts
            assert row.levels == i + 2 and hist.shape == (length, 40) and (hist.sum(1) == N).all()
            percent = 100.0 * hist.T / N
            L, D = axes(fig, x, 1.56, w, .44), axes(fig, x, .40, w, 1.02)
            letter(fig, x, 2.09, "ABCD"[i], f"{row.levels} levels")
            L.plot((np.arange(length) + .5) / LIFE, light[-length:] / d.L0, color=INK, lw=.8)
            L.set(xlim=(0, 12), ylim=(.76, 1.29), xticks=[], yticks=[.8, 1, 1.2], yticklabels=["0.8", "1", "1.2"])
            m = density(D, percent, (0, 12, 0, 1), 25)
            print(f"    {'ABCD'[i]}: largest cell {percent.max():.1f}%, {(percent > 8.19).sum()} cells above 8.19%, where 16-bit products overflow")
            assert percent.max() < 25
            D.set(xlim=(0, 12), xticks=[0, 5, 10], yticks=[0, .5, 1], yticklabels=["0", "0.5", "1"])
            if i == 0:
                L.set_ylabel(r"$L/L_0$"); D.set_ylabel("Individual albedo")
                fig.align_ylabels([L, D])
            else:
                L.set_yticklabels([]); D.set_yticklabels([])
    note(fig, x0 + 2 * w + 1.5 * gap, .06, "Time (daisy lifetimes)", ha="center")
    bar = fig.colorbar(m, cax=axes(fig, 5.08, .40, .08, 1.02), ticks=[0, 1, 4, 9, 16, 25])      # no cell lies above the scale
    bar.outline.set_linewidth(THIN); bar.ax.tick_params(labelsize=7, pad=2, size=2); bar.ax.set_title("%", fontsize=7, pad=3)
    return fig


# ---- Figure S15 ----
def returns():
    """Mean path of light, albedo and temperature around each arrival at the middle of three levels."""
    folder = excursions.HERE / "data"
    visits = pd.read_csv(folder / "parents.csv.gz", float_precision="round_trip").query("level == 1 and previous != 1 and reading == 1")
    runs = pd.read_csv(folder / "confirm.csv").query("levels == 3 and move == 2 and hold == 3 and spread == 1.54")
    before = pd.read_csv(folder / "preceding.csv", float_precision="round_trip").set_index("seed")
    when, first, paths = np.arange(-3, 3), excursions.STEPS - excursions.LAST, {0: [], 2: []}
    with np.load(folder / "confirm-1.npz") as z:
        for row in runs.itertuples():
            light, _ = excursions.schedule(3, 2, 3, 1.54, row.seed)
            albedo = np.r_[before.loc[row.seed].to_numpy(), z[f"{row.Index}_mean"]]
            for previous, v in visits[visits.seed == row.seed].groupby("previous"):
                t = v.t.to_numpy()[:, None] + when
                A, L = albedo[t - first + 3], light[t]
                T = temperature(A, L)
                assert np.allclose(T[:, 3], v.temperature) and np.allclose(A[:, 3], v.albedo) and (L[:, 3:] == d.L0).all()
                paths[previous].append(np.stack([L / d.L0, A, T]))
    paths = {p: np.concatenate(v, axis=1) for p, v in paths.items()}       # light, albedo, temperature x visits x readings
    check("returns after dim and after bright light", [v.shape[1] for v in paths.values()], [2051, 2060])
    check("mean albedo on arrival", [round(v[1, :, 3].mean(), 2) for v in paths.values()], [.58, .67])
    check("mean temperature on arrival (K)", [round(v[2, :, 3].mean()) for v in paths.values()], [305, 286])
    check("mean change over the first replacement (K)", [round((v[2, :, 4] - v[2, :, 3]).mean(), 1) for v in paths.values()], [-1.8, 2.5])
    check("returns brought closer to the optimum", [int((abs(v[2, :, 4] - d.TOPT) < abs(v[2, :, 3] - d.TOPT)).sum()) for v in paths.values()], [2051, 2060])
    fig = plt.figure(figsize=(COLUMN, 1.86))
    for i, (x, label, ylim, ticks, names) in enumerate((
            (.52, r"Irradiance $L/L_0$", (.76, 1.28), [.8, 1, 1.2], ["0.8", "1", "1.2"]),
            (2.36, "Mean albedo", (.54, .70), [.55, .60, .65, .70], ["0.55", "0.60", "0.65", "0.70"]),
            (4.18, "Temperature (K)", (283, 308), [285, d.TOPT, 305], ["285", "295.5", "305"]))):
        ax = axes(fig, x, .40, 1.20, 1.24)
        letter(fig, x - .50, 1.73, "ABC"[i])
        ax.axvspan(0, 2.25, color=PALE, lw=0, zorder=-2)
        for previous, c, size, face in ((2, GRAY, 4.2, "white"), (0, INK, 2.4, INK)):
            ax.plot(when, paths[previous][i].mean(0), "-o", color=c, ms=size, mfc=face, mew=.8 if face == "white" else 0)
        ax.set(xlim=(-3.25, 2.25), xticks=when, ylim=ylim, yticks=ticks, yticklabels=names, ylabel=label)
        ax.set_xticklabels([str(k).replace("-", "\N{MINUS SIGN}") for k in when])
        if i == 1:
            ax.text(-3.2, .690, "After bright light", size=7, color=WORD, va="center")
            ax.text(-3.2, .557, "After dim light", size=7, va="center")
        if i == 2:
            ax.axhline(d.TOPT, color=GRAY, lw=.8, ls=DASH, zorder=0)
    note(fig, 2.96, .06, "Updates relative to arrival at the middle light level", ha="center")
    return fig


# ---- Figure S16 ----
def communication():
    rows = pd.read_csv(EXPERIMENTS / "competition/data/trials.csv.gz")
    rows = rows.set_index(["stage", "seed", "sign"]).sort_index()[["T_start", "T_live", "T_masked"]]
    assert not rows.index.duplicated().any() and rows.groupby("stage").size().eq(400).all()
    good = (rows - d.TOPT).abs().le(BAND).groupby(["stage", "seed"]).all().groupby("stage").sum()    # both disturbances end in band
    check("histories correcting both in one update after 46 cycles, actual and gray west", good.loc["cycle46", ["T_live", "T_masked"]], [198, 0])
    seeds = np.sort(rows.index.unique("seed"))
    fig = plt.figure(figsize=(COLUMN, 3.52))

    # A: the two regions, one shared temperature, no exchange of seeds
    letter(fig, .02, 3.39, "A")
    ax = axes(fig, 0, 2.10, COLUMN, 1.42, bare=True)
    pitch, y, bus = .215, .80, .53
    west = .62 + pitch * np.arange(10); east = west[-1] + .92 + pitch * np.arange(6)
    k, l = d.DARK, d.LIGHT
    for xs, shades in ((west, (k, l, k, l, l, k, l, k, l, k)), (east, (l, k, k, l, k, l))):
        for x, a in zip(xs, shades):
            daisy(ax, x, y, a, r=.055)
            line(ax, [x, x], [y - .055, bus])
    for i in (2, 3, 6, 7):                                                 # 2,000 of the 5,000 western daisies
        ax.add_patch(Rectangle((west[i] - .088, y - .088), .176, .176, facecolor="none", edgecolor=INK, lw=.8, zorder=5))
    line(ax, [west[0], east[-1]], [bus, bus], lw=.8)
    mid = (west[0] + east[-1]) / 2
    arrow(ax, (mid - .06, bus), (mid - .06, .23), lw=.7); arrow(ax, (mid + .06, .23), (mid + .06, bus), lw=.7)
    ax.text(mid, .12, r"Planetary temperature $T$", ha="center", va="center")
    border = (west[-1] + east[0]) / 2
    ax.plot([border] * 2, [.62, 1.12], color=GRAY, lw=.7, ls=DASH)
    ax.text(border, 1.19, "no seeds cross", ha="center", size=7)
    ax.text(west[0] - .09, 1.01, "West: 5,000 daisies, shade altered in 2,000", size=7)
    ax.text(east[-1] + .09, 1.01, "East: 3,000 daisies", size=7, ha="right")

    # B: temperatures at the disturbance and one update later. The sideways position is the rank of the seed.
    B = axes(fig, .56, .40, 2.16, 1.42)
    letter(fig, .02, 1.88, "B")
    B.axhspan(d.TOPT - BAND, d.TOPT + BAND, color=PALE, lw=0, zorder=-2); B.axhline(d.TOPT, color=GRAY, lw=THIN, zorder=-1)
    spread = np.linspace(-.40, .40, len(seeds))
    for sign, x in ((-1, 0.), (1, 3.4)):
        now = rows.loc["cycle46"].xs(sign, level="sign").loc[seeds]
        lo, med, hi = np.percentile(now.T_start, [10, 50, 90])
        print(f"    B: sign {sign:+d}, at the disturbance {lo:.2f} {med:.2f} {hi:.2f}, one update later {now.T_live.median():.1f} (actual), {now.T_masked.median():.1f} (gray west)")
        B.plot([x - .32, x + .32], [med, med], color=INK, lw=1.4); B.plot([x, x], [lo, hi], color=INK, lw=.8)
        B.plot(x + 1 + spread, now.T_live, "o", color=BLUE, ms=1.5, mew=0, zorder=3)
        B.plot(x + 2 + spread, now.T_masked, "s", mec=ORANGE, mfc="white", ms=1.7, mew=.45, zorder=3)
    B.text(.45, 311.2, "At the disturbance", size=7)
    B.text(6.0, 291.0, "Actual temperature", size=7, color=BLUE, ha="right")
    B.text(6.0, 280.8, "East assumes a gray west", size=7, color=ORANGE, ha="right", va="top")
    B.set(xlim=(-.6, 6.05), ylim=(271, 317), yticks=[275, d.TOPT, 310], yticklabels=["275", "295.5", "310"], ylabel="Temperature (K)",
          xticks=[1, 4.4], xticklabels=["West darkened", "West lightened"])
    B.tick_params(axis="x", length=0, pad=4, labelsize=7.5)

    # C: populations that correct both disturbances
    C = axes(fig, 3.34, .40, 1.98, 1.42)
    letter(fig, 2.86, 1.88, "C")
    C.axvspan(138, 174, color=PALE, lw=0, zorder=-2)
    cycles = [f"cycle{j:02d}" for j in range(0, 47, 2)]
    t = 3 * np.arange(0, 47, 2)
    for col, c, mark, size, face in (("T_masked", ORANGE, "s", 3.4, "white"), ("T_live", BLUE, "o", 2.4, BLUE)):
        n = good.loc[cycles, col].to_numpy()
        C.plot(t, n, "-", marker=mark, color=c, ms=size, mfc=face, mew=.7, clip_on=False)
        C.plot([138, 174], [n[-1], good.loc["later", col]], color=c, ls=DOTS, lw=.8, marker=mark, ms=size, mfc=face, mew=.7, clip_on=False)
    C.text(78, 150, "Actual\ntemperature", size=7, color=BLUE, ha="right", va="center", linespacing=1.15)
    C.text(2, 12, "East assumes\na gray west", size=7, color=ORANGE, linespacing=1.15)
    C.text(156, 206, "Steady light", ha="center", va="bottom", size=7)
    C.set(xlim=(0, 174), ylim=(0, 203), xticks=[0, 69, 138, 174], yticks=[0, 100, 200], xlabel="Time (daisy lifetimes)", ylabel="Populations of 200")
    return fig


# ---- Figures S17 and S18 ----
def regions():
    folder = EXPERIMENTS / "regions/data"
    counts = pd.read_csv(folder / "profiles.csv").set_index(["date", "moved", "region", "bin"])["count"].sort_index()
    trial = pd.read_csv(folder / "placement.csv").query('climate == "shared" and seed == 323').set_index(["date", "moved"])
    fig = plt.figure(figsize=(COLUMN, 3.04))
    x0, w, gx, h, gy, y0 = .98, 1.38, .14, .56, .13, .82
    columns, got = (("cycles", 0, "After 46 cycles"), ("steady", 0, "Steady light"), ("steady", 1, "After mixing")), {}
    for j, (date, moved, title) in enumerate(columns):
        x = x0 + j * (w + gx)
        letter(fig, x, 2.91, "ABC"[j], title)
        for i, (region, size) in enumerate((("planet", 8000), ("west", 5000), ("east", 3000))):
            y = y0 + (2 - i) * (h + gy)
            n = got[region, j] = counts.loc[date, moved, region].to_numpy()
            assert len(n) == 50 and n.sum() == size
            ax = axes(fig, x, y, w, h)
            ax.stairs(100 * n / size, np.linspace(0, 1, 51), fill=True, color=GRAY, lw=0)
            ax.axvline(d.A0, color=INK, lw=THIN, ls=DASH)
            ax.set(xlim=(0, 1), ylim=(0, 22), yticks=[0, 10, 20], **THIRDS)
            if i < 2:
                ax.set_xticklabels([])
            if j:
                ax.set_yticklabels([])
            else:
                note(fig, .02, y + h / 2, region.capitalize(), va="center")
                if i == 1:
                    ax.set_ylabel("Daisies (%)")
        assert np.array_equal(got["planet", j], got["west", j] + got["east", j])
        note(fig, x + w / 2, .11, f"{trial.loc[(date, moved), 'two']:.1f} K", ha="center")
    assert np.array_equal(got["planet", 1], got["planet", 2])              # mixing leaves the planetary histogram unchanged
    check("daisies per population in the archived histograms", [got[r, 0].sum() for r in ("planet", "west", "east")], [8000, 5000, 3000])
    k = int(50 * d.A0)                                                     # the bin that holds founding gray
    check("B: western daisies in bins below founding gray, eastern daisies in bins above", [got["west", 1][:k].sum(), got["east", 1][k + 1:].sum()], [0, 0])
    note(fig, x0 + 1.5 * w + gx, .52, "Individual albedo", ha="center")
    rule(fig, .02, x0 + 3 * w + 2 * gx, .38)
    note(fig, .02, .11, "Error after\ntwo updates", va="baseline", linespacing=1.15)
    return fig


def organization():
    data = pd.read_csv(EXPERIMENTS / "regions/organization.csv").set_index(["stage", "seed"]).sort_index()
    after, old, new = (data.loc[stage] for stage in ("cycles", "steady", "mixed"))
    assert old.index.equals(new.index) and np.allclose(old.variance, new.variance, rtol=0, atol=1e-14)
    check("pairs, pairs in which mixing reduced the error", [len(old), int((new.two < old.two).sum())], [70, 70])
    check("median error after cycles, original locations, mixed (K)", [round(v.two.median(), 1) for v in (after, old, new)], [1.4, 8.0, 2.8])
    check("median ratio of the sensitivities", round((new.chi / old.chi).median(), 2), 4.62)
    share = [100 * (v.within / v.variance).median() for v in (after, old, new)]
    check("median share of variance within regions after steady light (%)", round(share[1]), 24)
    assert min(share[0], share[2]) > 99
    fig = plt.figure(figsize=(COLUMN, 2.12))
    for x, col, name, label in ((.46, "variance", "A", "Variance of albedo, whole planet"), (3.02, "within", "B", "Variance of albedo, within regions")):
        ax = axes(fig, x, .40, 2.34, 1.52)
        letter(fig, x - (.44 if name == "A" else .20), 1.99, name)
        ax.plot(np.stack((old[col], new[col])), np.stack((old.two, new.two)), color=LIGHT, lw=.45, zorder=1)
        ax.plot(new[col], new.two, "o", mec=ORANGE, mfc="white", ms=2.9, mew=.7, zorder=3)
        ax.plot(old[col], old.two, "o", color=BLUE, ms=2.9, mew=0, zorder=3)
        ax.set(xlim=(0, .178), ylim=(0, 10), yticks=range(0, 11, 2), xlabel=label, xticks=[0, .04, .08, .12, .16], xticklabels=["0", "0.04", "0.08", "0.12", "0.16"])
        if name == "A":
            ax.set_ylabel("Error after two updates (K)")
            ax.text(.080, 7.4, "Original\nlocations", color=BLUE, size=7, ha="right", va="center", linespacing=1.15)
            ax.text(.080, 3.6, "After mixing", color=ORANGE, size=7, ha="right", va="center")
        else:
            ax.set_yticklabels([])
    return fig


# ---- Figure S19 ----
def step_distribution():
    folder = Path(measure.__file__).parent / "data"
    fig = plt.figure(figsize=(COLUMN, 2.96))
    arms = (("coupled", BLUE, "Shared climate"), ("isolated", ORANGE, "Individual radiative\nequilibrium"))
    with np.load(folder / "course.npz") as course, np.load(folder / "densities.npz") as bins:
        late = lambda key: course[key][:, 601:]                            # one census every five lifetimes, the last 1,000 lifetimes
        for col, printed in ((0, [[.575, .666], [.574, .665]]), (1, [[.070, .070], [.024, .021]])):
            got = [[late(f"{arm}_grown_{sign}")[..., col].mean().round(3) for sign in ("dimmer", "brighter")] for arm, *_ in arms]
            check(("mean albedo", "mean standard deviation within a census")[col] + ", shared then isolated, dimmer then brighter", got, printed)
        for i, (sign, x, title) in enumerate((("dimmer", .52, "12% dimmer"), ("brighter", 3.10, "12% brighter"))):
            light = d.L0 * measure.LIGHT[sign]
            up, low = axes(fig, x, 1.78, 2.24, .95), axes(fig, x, .40, 2.24, .95)
            for y, name in ((2.82, "AB"[i]), (1.42, "CD"[i])):
                letter(fig, x - (.50 if i == 0 else .20), y, name)
            note(fig, x, 2.82, title)
            up.axhline(0, color=GRAY, lw=THIN, zorder=0)
            low.axvline(1 - d.SIGMA * d.TOPT**4 / (d.S * light), color=INK, lw=.8, ls=DOTS, zorder=4)
            for arm, c, word in arms:
                key = f"{arm}_grown_{sign}"
                early = temperature(course[key + "_early"][:, :41], light) - d.TOPT
                assert early.shape == (16, 41)
                up.plot(np.arange(41), early.mean(0), color=c, ls="-" if arm == "coupled" else (0, (3, 3)))
                p = 100 * measure.distributions(bins, key)[:, -1].mean(0).reshape(-1, 2).sum(1)       # pairs of bins of 0.005
                assert len(p) == 100 and abs(p.sum() - 100) < 1e-9
                low.stairs(p, np.linspace(0, 1, 101), fill=True, color=c, alpha=.18, lw=0)
                low.stairs(p, np.linspace(0, 1, 101), color=c, lw=.8)
                if i == 0:
                    low.text(*((.40, 5.2) if arm == "coupled" else (.51, 13.5)), word, color=c, size=7, ha="right", va="center", linespacing=1.15)
            up.set(xlim=(0, 40), ylim=(-10.5, 10.5), xticks=[0, 10, 20, 30, 40], yticks=[-10, -5, 0, 5, 10], xlabel="Lifetimes since the step")
            low.set(xlim=(0, 1), ylim=(0, 20), xticks=ALBEDO["yticks"], xticklabels=ALBEDO["yticklabels"], yticks=[0, 5, 10, 15, 20], xlabel="Individual albedo")
            if i:
                up.set_yticklabels([]); low.set_yticklabels([])
            else:
                up.set_ylabel("Temperature error (K)"); low.set_ylabel("Daisies (%)")
                fig.align_ylabels([up, low])
    return fig


# ---- Table S20 ----
def disconnection():
    data = pd.read_csv(EXPERIMENTS / "disconnection/data/counts.csv")
    ticks, edges = [f"b{k:02}" for k in range(extend.BINS)], np.linspace(0, 1, extend.BINS + 1)

    def profile(rule, light, phase, end, start):
        """Mean over 16 runs of the percentage of daisies in each of 60 bins."""
        g = data[(data.arm == rule) & (data.light == light) & (data.phase == phase) & (data.end == end)]
        assert len(g) == g.seed.nunique() == 16 and (g.start == start).all()
        share = 100 * (g[ticks].to_numpy() / (N * g.samples.to_numpy()[:, None])).mean(0)
        assert abs(share.sum() - 100) < 1e-9
        return share

    names = ("Shared\nclimate", "Isolated\ndaisies", "Shared,\nfixed offset", "Gray,\nfixed offset", "Same\nsite", "Random\nparent")
    # one gray fill per panel (steady light, brighter light or the brightest phase) and one ink outline (dimmer or dimmest)
    cells = (("constant", "all"),), (("up", "all"), ("down", "all")), (("slow", "max"), ("slow", "min")), (("fast", "max"), ("fast", "min"))
    fig = plt.figure(figsize=(COLUMN, 4.54))
    x0, w, gx, h, gy, y0 = 1.22, .96, .12, .485, .115, .40
    fill = "#B4BBC1"
    for i, (rule_, top) in enumerate(zip(extend.ORDER, (20, 40, 20, 60, 4, 4))):
        y = y0 + (5 - i) * (h + gy)
        letter(fig, .02, y + h / 2 - .045, "ABCDEF"[i])
        note(fig, .20, y + h / 2, names[i], va="center", size=7, linespacing=1.15)
        for j, column in enumerate(cells):
            ax = axes(fig, x0 + j * (w + gx), y, w, h)
            ax.axvline(d.A0, color=INK, lw=.7, ls=DOTS, zorder=1)
            for k, (light, phase) in enumerate(column):
                p = profile(rule_, light, phase, extend.DURATION, extend.DURATION - 1000)
                assert p.max() < top
                if k == 0:
                    ax.stairs(p, edges, color=fill, fill=True, lw=0, zorder=0)
                else:
                    ax.stairs(p, edges, color=INK, lw=.8, baseline=None, zorder=3)
            if i > 3 and j == 0:
                p = profile(rule_, "constant", "all", extend.NEUTRAL, extend.NEUTRAL - 10000)
                assert p.max() < top
                ax.stairs(p, edges, color=INK, lw=.8, ls=(0, (3, 1.5)), baseline=None, zorder=3)
            ax.set(xlim=(0, 1), ylim=(0, 1.04 * top), yticks=[0, top // 2, top], **THIRDS)
            if i < 5:
                ax.set_xticklabels([])
            if j:
                ax.set_yticklabels([])
    head = y0 + 6 * h + 5 * gy
    for j, word in enumerate(("Steady light", "12% step", "100 lifetimes", "4 lifetimes")):
        note(fig, x0 + j * (w + gx) + w / 2, head + .08, word, ha="center")
    note(fig, x0 + 2.5 * w + 2.5 * gx + w / 2, head + .27, "Cycle period", ha="center")
    rule(fig, x0 + 2 * (w + gx), x0 + 4 * w + 3 * gx, head + .22)
    W, H = fig.get_size_inches()
    for x, word, style in ((.20, "Steady light, brighter step or brightest phase", None), (2.60, "Dimmer step or dimmest phase", "-"), (4.42, "Later in E and F", (0, (3, 1.5)))):
        if style is None:
            fig.add_artist(Rectangle((x / W, (H - .135) / H), .20 / W, .075 / H, transform=fig.transFigure, facecolor=fill, lw=0))
        else:
            fig.add_artist(plt.Line2D([x / W, (x + .20) / W], [(H - .097) / H] * 2, color=INK, lw=.8, ls=style))
        note(fig, x + .25, H - .13, word, size=7)
    note(fig, x0 + 2 * w + 1.5 * gx, .06, "Individual albedo", ha="center")
    note(fig, .90, y0 + 3 * h + 2.5 * gy, "Daisies per bin (%)", rotation=90, ha="center", va="center")
    return fig


# ---- Figure S20 ----
def response_cycle():
    folder = EXPERIMENTS / "disconnection"
    data, fits = pd.read_csv(folder / "data/cycle_phase.csv"), pd.read_csv(folder / "data/timing.csv")
    fits = fits[fits.end == extend.DURATION].groupby(["light", "arm"])
    pairs = [("slow", "model"), ("slow", "own"), ("fast", "model"), ("fast", "own")]
    check("fitted amplitudes: slow A, B, fast A, B", fits.amplitude.median().loc[pairs].round(3), [.196, .211, .216, .111])
    check("fitted delays in lifetimes", fits.lag.median().loc[pairs].div(LIFE).round(2), [6.40, 5.04, .27, .75])
    mean = data.groupby(["light", "arm", "phase"])[["albedo", "error"]].mean()
    assert data.groupby(["light", "arm", "phase"]).size().eq(16).all()
    check("fast cycle, error at maximum light in A and B (K)", [round(mean.loc[("fast", arm, 10), "error"], 1) for arm in ("model", "own")], [.6, 33.1])
    check("fast cycle, albedo in B is largest when light returns to the mean (phase of 40)", mean.loc[("fast", "own"), "albedo"].idxmax(), 20)
    fig = plt.figure(figsize=(COLUMN, 3.02))
    for j, (name, period) in enumerate(extend.P.items()):
        length, x = period / LIFE, .56 + j * 2.50
        up, low = axes(fig, x, 1.62, 2.30, 1.06), axes(fig, x, .40, 2.30, 1.06)
        t = np.arange(period + 1) / LIFE
        light = d.L0 * (1 + .5 * np.sin(2 * np.pi * t / length))
        up.plot(t, 1 - d.SIGMA * d.TOPT**4 / (d.S * light), color=INK, lw=.8, ls=DOTS); low.axhline(0, color=INK, lw=.8, ls=DOTS)
        for arm, c in (("own", ORANGE), ("model", BLUE)):
            v = mean.loc[(name, arm)]
            assert len(v) == period
            for ax, key in ((up, "albedo"), (low, "error")):
                ax.plot(t, np.r_[v[key], v[key].iloc[0]], color=c)
        for ax in (up, low):
            ax.vlines(length * np.array([.25, .5, .75]), 0, 1, color=LIGHT, lw=THIN, zorder=0, transform=ax.get_xaxis_transform())
            ax.set(xlim=(0, length), xticks=np.linspace(0, length, 5))
        up.set(ylim=(.2, .82), yticks=[.2, .4, .6, .8], yticklabels=["0.2", "0.4", "0.6", "0.8"], xticklabels=[])
        low.set(ylim=(-42, 42), yticks=[-40, -20, 0, 20, 40])
        note(fig, x + 1.15, 2.89, f"{length:g} lifetimes per cycle", ha="center")
        for phase, word in ((.25, "Brightest"), (.75, "Dimmest")):
            up.text(phase, 1.02, word, transform=up.transAxes, ha="center", va="bottom", size=7)
        if j:
            up.set_yticklabels([]); low.set_yticklabels([])
            up.text(2.52, .25, "Needed for 295.5 K", size=7, ha="right", va="center", bbox=on())
            low.text(1.36, 28, "Isolated daisies", color=ORANGE, size=7, va="center", bbox=on())
            low.text(.08, -11, "Shared climate", color=BLUE, size=7, va="center", bbox=on())
        else:
            up.set_ylabel("Planetary albedo"); low.set_ylabel(r"$T-T_*$ (K)")
            fig.align_ylabels([up, low])
    note(fig, .56 + 2.40, .06, "Time within the cycle (daisy lifetimes)", ha="center")
    return fig


FIGURES = dict(tasks=(tasks, .952 * FULL, 6.04), reconstruction=(reconstruction, COLUMN, 3.92), regulator=(regulator, COLUMN, 1.31),
                 levels=(levels, COLUMN, 2.31), returns=(returns, COLUMN, 2.16), communication=(communication, COLUMN, 4.05),
                 regions=(regions, COLUMN, 3.19), organization=(organization, COLUMN, 2.59), step_distribution=(step_distribution, COLUMN, 3.46),
                 disconnection=(disconnection, COLUMN, 4.74), response_cycle=(response_cycle, COLUMN, 3.52))
