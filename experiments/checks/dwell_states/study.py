"""Compare ordered irradiance schedules with different numbers of levels."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[3] / "src" / "daisyworld"
sys.path.insert(0, str(CODE))
import switch  # noqa: E402  (the paper's model)

N, L0, OPT, TOPT = switch.N, switch.L0, switch.OPT, switch.TOPT
AMP, RISE, CYCLES, LAST, BINS = 0.63, 28, 92, 12, 40
SEEDS = range(16)
HOLD, RAMP = 10, 5


# ---------------------------------------------------------------- cycle shapes, values in [-1, 1]
def sinusoid(period):
    return np.sin(2 * np.pi * np.arange(period) / period)


def cubed(period):
    """sin^3: extrema at -1 and +1 and a level stretch at 0 (horizontal inflection)."""
    return sinusoid(period) ** 3


def two_harmonics(period):
    """sin x + sin 2x: four extrema, at about -1, -0.21, +0.21 and +1 after scaling."""
    x = 2 * np.pi * np.arange(period) / period
    f = np.sin(x) + np.sin(2 * x)
    return f / abs(f).max()


def triangle(period):
    """Constant rate of change between the extremes: the two turning points only."""
    x = np.arange(period) / period
    return 4 * np.abs(((x - 0.25) % 1) - 0.5) - 1


def staircase(n, hold=HOLD, ramp=RAMP):
    """n equally spaced levels visited up and then down, each visit a hold, joined by ramps.
    Returns the shape and, for each update, the level held (-1 on a ramp) and the visit."""
    levels = np.linspace(-1, 1, n)
    order = list(range(n)) + list(range(n - 2, 0, -1))
    shape, held, visit = [], [], []
    for k, i in enumerate(order):
        nxt = levels[order[(k + 1) % len(order)]]
        shape += [levels[i]] * hold
        held += [i] * hold
        visit += [k] * hold
        shape += list(np.linspace(levels[i], nxt, ramp + 2)[1:-1])
        held += [-1] * ramp
        visit += [-1] * ramp
    return np.array(shape), np.array(held), np.array(visit)


def two_plateaus(period, ramp=RAMP):
    return staircase(2, hold=period // 2 - ramp, ramp=ramp)[0]


def staircase_fixed(n, period):
    """n levels within a fixed period: each visit is a hold and a ramp half as long."""
    visit = period / (2 * (n - 1))
    ramp = max(2, round(visit / 3))
    return staircase(n, hold=max(1, round(visit) - ramp), ramp=ramp)


def mean_hold(m, period=60, ramp=RAMP):
    """Dim, mean and bright levels with the mean held for m updates per visit (m = 0: no hold)."""
    e = (period - 2 * m - 4 * ramp) // 2
    up = np.linspace(0, 1, ramp + 2)[1:-1]
    zero = np.zeros(m)
    return np.concatenate([zero, up, np.ones(e), up[::-1], zero, -up, -np.ones(e), -up[::-1]])


def conditions2():
    out = {}
    for period in (45, 60, 90, 120):
        for n in (2, 3, 4, 5):
            shape = staircase_fixed(n, period)[0]
            out[f"{n} levels in {len(shape)}"] = shape
    for m in (0, 4, 10, 16):
        out[f"mean held {m}"] = mean_hold(m)
    return out


def conditions():
    out = {}
    for n in (2, 3, 4, 5):
        out[f"staircase {n}"] = staircase(n)[0]
    for period in (30, 60, 90, 120):
        out[f"sinusoid {period}"] = sinusoid(period)
    for period in (60, 90, 120):
        out[f"two plateaus {period}"] = two_plateaus(period)
    for period in (60, 90):
        out[f"cubed sine {period}"] = cubed(period)
        out[f"two harmonics {period}"] = two_harmonics(period)
    out["triangle 60"] = triangle(60)
    return out


# ---------------------------------------------------------------- one run
def run(job):
    name, shape, seed = job
    rng = np.random.default_rng(2000 + seed)
    a = np.full(N, OPT)
    period = len(shape)
    hists = np.zeros((LAST * period, BINS), dtype=np.uint16)
    temps = np.full(LAST * period, np.nan)
    means = np.full(LAST * period, np.nan)
    for cycle in range(CYCLES):
        strength = AMP * min(1.0, cycle / RISE)
        for j, s in enumerate(shape):
            k = (cycle - (CYCLES - LAST)) * period + j
            if k >= 0:
                hists[k] = np.histogram(a, bins=BINS, range=(0., 1.))[0]
                means[k] = a.mean()
            temp = switch.update(a, L0 + strength * s, rng, True)
            if temp is None:
                return name, seed, cycle + 1, None, None, None
            if k >= 0:
                temps[k] = temp
    return name, seed, 0, hists, temps, means


# ---------------------------------------------------------------- analysis
def groups(hist, valley=0.35, floor=0.05):
    """Peaks of the smoothed distribution that are separated from their neighbours by a trough
    more than 35% below the lower of the two, the paper's criterion for a split. Returns the
    peak bins, the bins of the troughs between them and the smoothed curve."""
    s = np.convolve(np.pad(hist.astype(float), 1, mode="edge"), [.25, .5, .25], "valid")
    left = np.r_[-np.inf, s[:-1]]
    right = np.r_[s[1:], -np.inf]
    peaks = [int(i) for i in np.nonzero((s > left) & (s >= right) & (s > floor * s.max()))[0]]
    merged = True
    while merged and len(peaks) > 1:
        merged = False
        for k in range(len(peaks) - 1):
            i, j = peaks[k], peaks[k + 1]
            if 1 - s[i:j + 1].min() / min(s[i], s[j]) < valley:
                peaks.pop(k if s[i] < s[j] else k + 1)
                merged = True
                break
    cuts = [int(i + np.argmin(s[i:j + 1])) for i, j in zip(peaks[:-1], peaks[1:])]
    return peaks, cuts, s


def present(hist, min_share=0.03):
    """Groups present at one moment: albedo and share of each peak holding at least 3% of the daisies."""
    pk, cuts, _ = groups(hist)
    sh = shares(hist[None], cuts)[0]
    return [(centre(q), x) for q, x in zip(pk, sh) if x >= min_share]


def shares(hists, cuts):
    edges = [0] + [c + 1 for c in cuts] + [hists.shape[-1]]
    return np.stack([hists[..., lo:hi].sum(-1) for lo, hi in zip(edges[:-1], edges[1:])], -1) / N


def centre(b):
    return (b + 0.5) / BINS


def table(path, shapes):
    data = np.load(path, allow_pickle=True)
    print("Groups present at the same time, counted at every update of the last 12 cycles (16 runs per shape).")
    print("A group is a peak separated by a trough more than 35% below its lower neighbour and holding at")
    print("least 3% of the daisies. A lifetime is ten updates; the irradiance stays within 50% of its mean.")
    print()
    print(f"{'cycle shape':20s} {'lifetimes':>9s} {'done':>6s}   {'time with 1/2/3/4+ groups':>26s}   {'runs by usual number 1/2/3/4+':>30s}   groups at the usual number: albedo (share)")
    usual_of = {}
    for name, shape in shapes.items():
        stopped, hists = data[name + "/stopped"], data[name + "/hists"]
        if len(hists) == 0:
            print(f"{name:20s} {len(shape)/10:9.1f} {0:>3d}/{len(stopped):<2d}   reproduction stopped in every run")
            continue
        frac, usual, typical = [], [], []
        for run_hists in hists:
            found = [present(h) for h in run_hists]
            c = np.array([len(f) for f in found])
            frac.append([np.mean(c == 1), np.mean(c == 2), np.mean(c == 3), np.mean(c >= 4)])
            u = int(np.bincount(c).argmax())
            usual.append(u)
            sel = np.array([f for f in found if len(f) == u])       # times x groups x (albedo, share)
            typical.append((u, np.median(sel, axis=0)))
        frac = np.mean(frac, axis=0)
        tally = [sum(u == k for u in usual) for k in (1, 2, 3)] + [sum(u >= 4 for u in usual)]
        mode = max(set(usual), key=usual.count)
        sel = np.array([x for u, x in typical if u == mode])
        where = "  ".join(f"{np.median(sel[:, g, 0]):.2f} ({np.median(sel[:, g, 1]):.0%})" for g in range(mode))
        timing = "/".join(f"{100*x:.0f}%" for x in frac)
        print(f"{name:20s} {len(shape)/10:9.1f} {len(hists):>3d}/{len(stopped):<2d}   {timing:>26s}   {'/'.join(map(str, tally)):>30s}   {where}")
        usual_of[name] = mode
    return usual_of


def reading(path):
    """Staircases of the first batch: is the level held readable from the mean albedo?"""
    data = np.load(path, allow_pickle=True)
    print()
    print("Staircases: how well the mean albedo at the end of each hold identifies the level held, and the")
    print("temperature error. The reading rule is fixed on six cycles and tested on the next six.")
    print(f"{'cycle shape':14s} {'levels':>6s} {'level read from albedo':>24s} {'chance':>7s} {'RMS error, living':>18s} {'fixed gray':>11s}")
    for n in (2, 3, 4, 5):
        name = f"staircase {n}"
        shape, held, visit = staircase(n)
        period = len(shape)
        temps, means = data[name + "/temps"], data[name + "/means"]
        if len(means) == 0:
            print(f"{name:14s} {n:6d}  reproduction stopped in every run")
            continue
        ends = np.array([j for j in range(period) if held[j] >= 0 and (j + 1 == period or held[j + 1] < 0)])
        acc = []
        for m in means:
            x = m.reshape(LAST, period)[:, ends]             # cycles x visits
            train, test = x[:LAST // 2], x[LAST // 2:]
            cent = np.array([train[:, held[ends] == lev].mean() for lev in range(n)])
            guess = np.argmin(abs(test[..., None] - cent[None, None, :]), -1)
            acc.append(np.mean(guess == held[ends][None, :]))
        light = L0 + AMP * np.tile(shape, LAST)
        fixed = (switch.S * light * (1 - OPT) / switch.SIG) ** .25
        rms = np.sqrt(np.mean((temps - TOPT) ** 2, axis=1))
        print(f"{name:14s} {n:6d} {np.mean(acc):23.0%} {1/n:7.0%} {np.median(rms):15.1f} K {np.sqrt(np.mean((fixed - TOPT) ** 2)):9.1f} K")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "run2", "table", "table2"):
        sys.exit(__doc__)
    path = Path(sys.argv[2])
    shapes = conditions2() if sys.argv[1].endswith("2") else conditions()
    if sys.argv[1].startswith("table"):
        table(path, shapes)
        if sys.argv[1] == "table":
            reading(path)
        return
    jobs = [(name, shape, seed) for name, shape in shapes.items() for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs, chunksize=4))
    out = {}
    for name in shapes:
        mine = [r for r in results if r[0] == name]
        done = [r for r in mine if r[2] == 0]
        out[name + "/stopped"] = np.array([r[2] for r in mine])
        out[name + "/seeds"] = np.array([r[1] for r in done])
        out[name + "/hists"] = np.array([r[3] for r in done]) if done else np.zeros((0, 0, BINS))
        out[name + "/temps"] = np.array([r[4] for r in done]) if done else np.zeros((0, 0))
        out[name + "/means"] = np.array([r[5] for r in done]) if done else np.zeros((0, 0))
    np.savez_compressed(path, **out)
    print("wrote", path)


if __name__ == "__main__":
    main()
