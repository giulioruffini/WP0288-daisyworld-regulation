"""Change the two halves of the irradiance cycle independently."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROBUST = Path(__file__).resolve().parents[2] / "controls"
sys.path.insert(0, str(ROBUST))
from bounds import edges, sw, treatment  # noqa: E402
from replay import LAST, SEEDS, STEPS, digest, evaluate  # noqa: E402

FULL = sw.AMP                                   # 0.63, half the mean irradiance of 1.26
SHARES = (.50, .45, .40, .35, .30, .25, .20)
CONDITIONS = ([(round(s * sw.L0, 4), FULL) for s in SHARES]              # bright half reduced
              + [(FULL, round(s * sw.L0, 4)) for s in SHARES[1:5]]       # dim half reduced, for contrast
              + [(round(.40 * sw.L0, 4),) * 2])                          # both at 40% alternative


def start(seed, up, down):
    """Initialize a trajectory with separate amplitudes above and below the mean."""
    rng = np.random.default_rng(seed)
    rng.normal(sw.OPT, .02, sw.N)
    err = sw.weather(rng.normal(0, 1, STEPS), None)
    t = np.arange(STEPS)
    s = np.sin(2 * np.pi * t / sw.PERIOD)
    strength = np.where(s > 0, up, down) * np.clip(t / 840, 0, 1)
    return np.full(sw.N, sw.OPT), (sw.L0 + strength * s) * (1 + err), rng


def trace(job):
    seed, up, down, parts = job
    a, levels, rng = start(seed, up, down)
    rule = treatment("clip", 0., 1.)
    rows = []
    for part, light, stream in (("exposure", levels, 0), ("steady", np.full(sw.LENGTH, sw.L0), 202),
                                ("return", levels, 203))[:parts]:
        if stream:
            rng = np.random.default_rng([288, seed, stream])
        temps, means, done = [], [], True
        for level in light:
            means.append(a.mean())
            temp = rule(a, level, rng, True)
            if temp is None:
                done = False
                break
            temps.append(temp)
        row = dict(seed=seed, up=up, down=down, part=part, complete=int(done), steps=len(temps))
        if done:
            tail = np.array(temps[-LAST:])
            fixed = (sw.S * light[-LAST:] * (1 - sw.OPT) / sw.SIG) ** .25
            row.update(rms=float(np.sqrt(np.mean((tail - sw.TOPT) ** 2))),
                       fixed_rms=float(np.sqrt(np.mean((fixed - sw.TOPT) ** 2))),
                       Amin=min(means[-LAST:]), Amax=max(means[-LAST:]), sha256=digest(a),
                       **edges(a, 0., 1.), **evaluate(a, seed))
        rows.append(row)
        if not done:
            break
    return rows


TIMES = (0, 120, 240, 480, 600, 900, 1200, 1800)


def abrupt(job):
    """The paper's re-exposure test (src/daisyworld/rechallenge.py, arm constant, unmatched):
    after t updates of steady light, a copy meets the last 18 cycles of its exposure at once."""
    seed, up, down = job
    a, levels, rng = start(seed, up, down)
    rule = treatment("clip", 0., 1.)
    for level in levels:
        if rule(a, level, rng, True) is None:
            return []
    last = levels[-LAST:]
    rng = np.random.default_rng([288, seed, 202])
    rows = []
    for t in range(TIMES[-1] + 1):
        if t > 0 and rule(a, sw.L0, rng, True) is None:
            raise RuntimeError("no eligible parent under steady light")
        if t in TIMES:
            x, test, steps = a.copy(), np.random.default_rng([288, seed, 203]), 0
            for level in last:
                if rule(x, level, test, True) is None:
                    break
                steps += 1
            rows.append(dict(seed=seed, up=up, down=down, generation=t, split=sw.snapshot(a, t)["split"],
                             steps=steps, one_cycle=int(steps >= sw.PERIOD), complete=int(steps == LAST)))
    return rows


def abrupt_table(path):
    rows = list(csv.DictReader(open(path)))
    pct = lambda x: f"{100 * float(x) / sw.L0:.0f}%"
    print("Populations that survive the last 18 cycles met at once / that still have two peaks, by updates of steady light")
    print(f"{'bright':>7s} {'dim':>5s} {'entered':>8s}   " + "   ".join(f"{t:>7d}" for t in TIMES))
    for up, down in dict.fromkeys((r["up"], r["down"]) for r in rows):
        mine = [r for r in rows if (r["up"], r["down"]) == (up, down)]
        cells = []
        for t in TIMES:
            x = [r for r in mine if int(r["generation"]) == t]
            cells.append(f"{sum(int(r['complete']) for r in x):>3d}/{sum(int(r['split']) for r in x):<3d}")
        print(f"{'+' + pct(up):>7s} {'-' + pct(down):>5s} {len(mine) // len(TIMES):>8d}   " + "   ".join(cells))


def table(path):
    rows = list(csv.DictReader(open(path)))
    pct = lambda x: f"{100 * float(x) / sw.L0:.0f}%"
    med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")
    for part in dict.fromkeys(r["part"] for r in rows):
        print({"exposure": "After 46 cycles from gray", "steady": "After 360 lifetimes of steady light",
               "return": "After the same 46 cycles again"}[part])
        print(f"{'bright':>7s} {'dim':>5s} {'entered':>8s} {'complete':>9s} {'two peaks':>10s} {'rapid':>6s} {'gray':>5s} "
              f"{'error':>7s} {'fixed gray':>11s} {'at 1':>6s} {'>=0.99':>7s} {'light shade':>12s} {'dark shade':>11s} {'planet albedo':>14s}")
        for up, down in dict.fromkeys((r["up"], r["down"]) for r in rows):
            mine = [r for r in rows if (r["up"], r["down"]) == (up, down) and r["part"] == part]
            if not mine:
                continue
            done = [r for r in mine if int(r["complete"])]
            f = lambda k: [float(r[k]) for r in done if r[k] not in ("", "None")]
            if not done:
                print(f"{'+' + pct(up):>7s} {'-' + pct(down):>5s} {len(mine):>8d} {0:>9d}")
                continue
            print(f"{'+' + pct(up):>7s} {'-' + pct(down):>5s} {len(mine):>8d} {len(done):>9d} {int(sum(f('split'))):>10d} {int(sum(f('rapid'))):>6d} "
                  f"{int(sum(f('gray'))):>5d} {med(f('rms')):>5.1f} K {med(f('fixed_rms')):>9.1f} K {med(f('at_high')):>6.0f} {med(f('top_bin')):>7.0f} "
                  f"{med(f('high_shade')):>12.2f} {med(f('low_shade')):>11.2f} {med(f('Amin')):>8.2f}-{med(f('Amax')):.2f}")
        print()


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("exposure", "return", "abrupt", "table"):
        sys.exit(__doc__)
    path = Path(sys.argv[2])
    if sys.argv[1] == "table":
        (abrupt_table if "generation" in open(path).readline() else table)(path)
        return
    if path.exists():
        raise FileExistsError(path)
    if sys.argv[1] == "exposure":
        jobs = [(s, up, down, 1) for up, down in CONDITIONS for s in SEEDS]
    else:
        v = [float(x) for x in sys.argv[3:]]
        jobs = [(s, v[i], v[i + 1], 3) for i in range(0, len(v), 2) for s in SEEDS]
    fn = trace
    if sys.argv[1] == "abrupt":
        fn, jobs = abrupt, [j[:3] for j in jobs]
    with ProcessPoolExecutor(3) as pool:
        rows = [r for group in pool.map(fn, jobs, chunksize=5) for r in group]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (abrupt_table if sys.argv[1] == "abrupt" else table)(path)


if __name__ == "__main__":
    main()
