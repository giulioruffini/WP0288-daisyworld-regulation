"""Vary the duration, speed and range of transitions among irradiance levels."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402
from study import switch, N, L0, OPT, TOPT, BINS  # noqa: E402

LENGTH, RISE, LATE = 6000, 1800, 1440
LEVELS = (2, 3, 4, 5)
GRID = [(ramp, hold, ratio) for ratio in (1.25, 1.4, 1.6) for hold in (10, 20, 40) for ramp in (2, 5, 10)]
# Second screen: the ratio of the brightest to the dimmest level is fixed and divided into n - 1 equal jumps.
GRID2 = [(ramp, hold, total, q) for q in (20., 40.) for total in (1.6, 1.9, 2.3, 2.8) for hold in (10, 20) for ramp in (2, 5)]


def sequence(n, hold, ramp, rng):
    """Position of the irradiance in units of the level spacing, centred on zero, and the level
    held (-1 while moving), for every update."""
    pos, held, prev = [], [], None
    centre = (n - 1) / 2
    while len(pos) < LENGTH:
        for i in rng.permutation(n):
            if prev is not None and ramp:
                pos += list(np.linspace(prev - centre, i - centre, ramp + 2)[1:-1])
                held += [-1] * ramp
            pos += [i - centre] * hold
            held += [int(i)] * hold
            prev = i
    return np.array(pos[:LENGTH]), np.array(held[:LENGTH])


def run(job):
    n, ramp, hold, ratio, seed, keep = job[:6]
    q = job[6] if len(job) > 6 else switch.Q
    total = job[7] if len(job) > 7 else 0.0
    rng = np.random.default_rng([2026, 1217, 7, n, ramp, hold, int(1000 * ratio), seed, int(q)])
    pos, held = sequence(n, hold, ramp, rng)
    a = np.full(N, OPT)
    counts, means, hists = np.empty(LATE, dtype=int), np.empty(LATE), []
    skipped = 0
    for t in range(LENGTH):
        light = L0 * ratio ** (pos[t] * min(1.0, t / RISE))
        k = t - (LENGTH - LATE)
        if k >= 0:
            h = np.histogram(a, bins=BINS, range=(0., 1.))[0]
            counts[k] = len(study.present(h))
            means[k] = a.mean()
            if keep:
                hists.append(h)
        if switch.update(a, light, rng, True, offset=q) is None:
            skipped += 1
    hd = held[-LATE:]
    ends = np.array([j for j in range(LATE - 1) if hd[j] >= 0 and hd[j + 1] < 0])
    half = len(ends) // 2
    cent = np.array([means[ends[:half]][hd[ends[:half]] == lev].mean() if np.any(hd[ends[:half]] == lev) else np.nan
                     for lev in range(n)])
    guess = np.nanargmin(abs(means[ends[half:], None] - cent[None, :]), axis=1)
    row = dict(levels=n, ramp=ramp, hold=hold, ratio=ratio, total=total, q=q, seed=seed, skipped=skipped / LENGTH,
               usual=int(np.bincount(counts).argmax()), exact=float(np.mean(counts == n)),
               reading=float(np.mean(guess == hd[ends[half:]])))
    return (row, np.array(hists, dtype=np.uint16), ratio ** pos[-LATE:] * L0) if keep else (row, None, None)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def show(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in r:
            r[k] = float(r[k])
    fixed_total = any(r.get("total", 0) for r in rows)
    wide = "total" if fixed_total else "ratio"
    settings = sorted({(r["ramp"], r["hold"], r[wide], r.get("q", 20.)) for r in rows})
    pick = lambda s, n: [r for r in rows if (r["ramp"], r["hold"], r[wide], r.get("q", 20.)) == s and r["levels"] == n]
    runs = len(pick(settings[0], 2))
    table = []
    for s in settings:
        cells, score = [], 0.0
        for n in LEVELS:
            mine = pick(s, n)
            match = sum(r["usual"] == n for r in mine)
            score += match / len(mine)
            cells.append((match, len(mine), np.mean([r["exact"] for r in mine]), np.mean([r["skipped"] for r in mine]),
                          np.mean([r["reading"] for r in mine]), sum(r["skipped"] == 0 for r in mine),
                          int(np.bincount([int(r["usual"]) for r in mine]).argmax())))
        table.append((score, s, cells))
    table.sort(key=lambda x: -x[0])
    print(f"Runs whose usual number of groups equals the number of levels (of {runs}), then in brackets: the most common usual number /")
    print("share of time with exactly as many groups as levels / updates skipped / level read from the albedo.")
    print("Width: " + ("ratio of the brightest to the dimmest level, divided into equal jumps." if fixed_total else
                       "ratio between adjacent levels.") + " q: patch contrast in K per unit of albedo (20 in the paper).")
    print("Sorted by the sum over the four numbers of levels.")
    print()
    print(f"{'move':>5s} {'hold':>5s} {'width':>6s} {'q':>4s}   " + "   ".join(f"{str(n) + ' levels':^30s}" for n in LEVELS) + "   runs with no skipped update (2/3/4/5 levels)")
    for score, (ramp, hold, width, q), cells in table:
        body = "   ".join(f"{c[0]:>2d}/{c[1]:<2d} [{c[6]} /{100*c[2]:3.0f}% /{100*c[3]:3.0f}% /{100*c[4]:3.0f}%]" for c in cells)
        print(f"{ramp:5.0f} {hold:5.0f} {width:6.2f} {q:4.0f}   {body}   {'/'.join(str(c[5]) for c in cells)}")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("screen", "screen2", "confirm", "confirm2", "show"):
        sys.exit(__doc__)
    path = Path(sys.argv[2])
    if sys.argv[1] == "show":
        show(path)
        return
    if sys.argv[1] == "screen":
        jobs = [(n, ramp, hold, ratio, seed, False) for ramp, hold, ratio in GRID for n in LEVELS for seed in range(8)]
    elif sys.argv[1] == "screen2":
        jobs = [(n, ramp, hold, total ** (1 / (n - 1)), seed, False, q, total)
                for ramp, hold, total, q in GRID2 for n in LEVELS for seed in range(8)]
    elif sys.argv[1] == "confirm2":
        args = [float(x) for x in sys.argv[3:]]
        chosen = [(int(args[i]), int(args[i + 1]), args[i + 2], args[i + 3]) for i in range(0, len(args), 4)]
        jobs = [(n, ramp, hold, total ** (1 / (n - 1)), seed, seed == 100, q, total)
                for ramp, hold, total, q in chosen for n in LEVELS for seed in range(100, 124)]
    else:
        args = [float(x) for x in sys.argv[3:]]
        chosen = [(int(args[i]), int(args[i + 1]), args[i + 2]) for i in range(0, len(args), 3)]
        jobs = [(n, ramp, hold, ratio, seed, seed == 100) for ramp, hold, ratio in chosen for n in LEVELS
                for seed in range(100, 124)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs, chunksize=4))
    write(path, [r for r, _, _ in results])
    kept = {f"{r['levels']}-{r['ramp']}-{r['hold']}-{r['total'] or r['ratio']}-{r['q']:.0f}": (h, light) for r, h, light in results if h is not None}
    if kept:
        np.savez_compressed(path.with_suffix(".npz"), **{k + "/hists": v[0] for k, v in kept.items()},
                            **{k + "/light": v[1] for k, v in kept.items()})
    print("wrote", path)


if __name__ == "__main__":
    main()
