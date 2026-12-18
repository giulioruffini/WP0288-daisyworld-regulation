"""Replay the 20-lifetime forcing and intervene on inheritance."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "studies" / "mutator"
sys.path.insert(0, str(PILOT))
import pilot as p  # noqa: E402

sw = p.sw
N, D = p.N, p.D
PERIOD, AMP = 200, 0.63
TAIL = 10 * PERIOD
ARMS = ("inherited", "permuted", "independent", "inert", "reflected", "lower", "upper")
BINS = (20, 30, 40)
TERMS = ("expected", "draws", "deaths", "noise", "boundary")


def peaks(unit, width, n):
    """Match switch.distribution on scaled log sizes and add separation and mass."""
    count = np.bincount(np.minimum((unit * n).astype(int), n - 1), minlength=n)
    s = np.convolve(np.pad(count, 1, mode="edge"), [.25, .5, .25], "valid")
    tops = np.flatnonzero((s > np.r_[-np.inf, s[:-1]]) &
                          (s >= np.r_[s[1:], -np.inf]) & (s > .05 * s.max()))
    if len(tops) < 2:
        return 0., False
    i, j = sorted(sorted(tops, key=lambda a: s[a])[-2:])
    v = i + np.argmin(s[i:j+1])
    depth = 1 - s[v] / min(s[i], s[j])
    # Exclude the trough bin from both sides when checking population shares.
    enough = min(count[:v].sum(), count[v+1:].sum()) >= .10 * len(unit)
    return depth, depth > .35 and enough and (j - i) * width / n >= np.log(2)


def reflect(values, lo, hi):
    """Reflect out-of-range values in log space, allowing repeated reflections."""
    at = (values < lo) | (values > hi)
    if at.any():
        w = np.log(hi) - np.log(lo)
        z = (np.log(values[at]) - np.log(lo)) % (2 * w)
        values[at] = np.exp(np.log(lo) + np.minimum(z, 2 * w - z))
    return np.clip(values, lo, hi)


def run(job):
    arm, seed = job
    rng = np.random.default_rng([2026, 1218, 5, PERIOD, int(1000 * AMP), 1, seed])
    disrupt = np.random.default_rng([2026, 1218, 810, seed])
    lo = p.LOW / 2 if arm == "lower" else p.LOW
    hi = 2 * p.HIGH if arm == "upper" else p.HIGH
    width = np.log(hi) - np.log(lo)
    t = np.arange(p.STEPS)
    light = p.L0 + AMP * np.minimum(1., t / p.RISE) * np.sin(2 * np.pi * t / PERIOD)
    a, m = np.full(N, sw.OPT), np.full(N, p.START)
    x, temps = np.log(m), np.empty(p.STEPS)
    balance = np.zeros(len(TERMS))
    skipped, first_miss, track = 0, 0, []
    snapshots = np.empty((TAIL, 10))
    for j in range(p.STEPS):
        if j % 2000 == 0:
            track.append(np.exp(x.mean()))
        A = a.mean()
        T = (sw.S * light[j] * (1 - A) / sw.SIG) ** .25
        temps[j] = T
        w = np.maximum(0., 1 - sw.K * (T + sw.Q * (A - a) - p.TOPT) ** 2)
        total = w.sum()
        if total < 1e-9:
            skipped += 1
            first_miss = first_miss or (j + 1)
        else:
            deaths = rng.choice(N, D, replace=False)
            parents = rng.choice(N, D, p=w / total)
            size = p.START if arm == "inert" else m[parents]
            children = np.clip(a[parents] + rng.normal(0, 1, D) * size, 0, 1)
            donors = disrupt.integers(N, size=D) if arm == "independent" else parents
            noise = p.COPY * rng.normal(0, 1, D)
            raw = m[donors] * np.exp(noise)
            copies = reflect(raw, lo, hi) if arm == "reflected" else np.clip(raw, lo, hi)
            # All quantities in this identity are evaluated before replacement.
            avg = x.mean()
            expected = avg if arm == "independent" else (w * x).sum() / total
            actual = x[donors].mean()
            eps = noise.mean()
            balance += (D / N) * np.array([expected - avg, actual - expected,
                                          avg - x[deaths].mean(), eps,
                                          np.log(copies).mean() - actual - eps])
            if arm == "permuted":
                disrupt.shuffle(copies)
            a[deaths], m[deaths], x[deaths] = children, copies, np.log(copies)

        k = j - (p.STEPS - TAIL)
        if k >= 0:
            unit = np.clip((x - np.log(lo)) / width, 0., 1.)
            sep = [peaks(unit, width, b) for b in BINS]
            if k % PERIOD == 0:
                for (depth, _), b in zip(sep, BINS):
                    assert abs(depth - sw.distribution(unit, bins=b)[0]) < 1e-12
            low, high = (m < p.START).mean(), (m > .08).mean()
            snapshots[k] = (sep[1][0] > .35, *(s[1] for s in sep),
                            min(low, high) >= .10, low, high,
                            (m == lo).mean(), (m == hi).mean(),
                            ((a == 0.) | (a == 1.)).mean())

    assert np.array_equal(x, np.log(m))
    residual = x.mean() - np.log(p.START) - balance.sum()
    assert abs(residual) < 1e-10
    q = np.percentile(m, [10, 50, 90])
    passed = snapshots[:, 2].reshape(-1, PERIOD)
    result = dict(arm=arm, seed=seed, skipped=skipped, first_miss=first_miss,
                  error=np.sqrt(np.mean((temps[-TAIL:] - p.TOPT) ** 2)),
                  mutation=np.exp(x.mean()), low=q[0], median=q[1], high=q[2],
                  spread=a.std(), split=int(sw.distribution(a)[0] > .35),
                  course=" ".join(f"{z:.4f}" for z in track),
                  min_cycle=passed.mean(axis=1).min(), end=int(passed[-1, -1]),
                  **dict(zip(TERMS, balance)), residual=residual)
    fields = ("trough", "both20", "both30", "both40", "separated",
              "small", "large", "at_low", "at_high", "shade_edge")
    result.update(zip(fields, snapshots.mean(axis=0)))
    return result


def check(rows):
    with (PILOT / "pilot.csv").open() as f:
        ref = {int(r["seed"]): r for r in csv.DictReader(f) if r["condition"] == "20 lifetimes"}
    assert len(rows) == len(ARMS) * len(p.SEEDS)
    table = {(r["arm"], int(r["seed"])): r for r in rows}
    for seed in p.SEEDS:
        row = table["inherited", seed]
        for col in ("error", "mutation", "low", "median", "high", "spread", "split", "skipped"):
            assert abs(float(row[col]) - float(ref[seed][col])) < 1e-12, (seed, col)
        assert row["course"] == ref[seed]["course"]
        for arm in ARMS:
            r = table[arm, seed]
            assert abs(np.log(float(r["mutation"]) / p.START) - sum(float(r[c]) for c in TERMS)) < 1e-10
            assert 0 <= float(r["min_cycle"]) <= float(r["both30"]) <= float(r["trough"]) <= 1
    print(f"Verified {len(ref)} original histories and {len(table)} log-size balances.")


def report(rows):
    print("Medians across runs. Uninterrupted and majority are counts out of 12.")
    keys = "error both20 both30 both40 min_cycle separated small large at_low at_high expected boundary".split()
    print("arm uninterrupted majority", *keys)
    for arm in ARMS:
        part = [r for r in rows if r["arm"] == arm]
        print(arm, sum(int(r["skipped"]) == 0 for r in part),
              sum(float(r["both30"]) > .5 for r in part),
              *(f"{np.median([float(r[k]) for r in part]):.5g}" for k in keys))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--run", action="store_true", help="generate a new file")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.run:
        if args.file.exists():
            raise FileExistsError(args.file)
        jobs = [(a, s) for a in ARMS for s in p.SEEDS]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(run, jobs))
        check(rows)
        with args.file.open("x", newline="") as out:
            writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with args.file.open() as src:
            rows = list(csv.DictReader(src))
        check(rows)
    report(rows)
