"""Replay the three-level histories and measure the advantage of each shade."""
import argparse
import csv
import gzip
import hashlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from excursions import N, STEPS, LAST, schedule, histogram, study, sw

DARK, MIDDLE, PALE = range(3)
NAMES = ("dark", "middle", "pale")


def measure(a, temp, h):
    """Use the exact reproductive weights of the individuals in each group."""
    result = {key: "" for key in ("winner", "fixed_winner", *[
        f"{k}_{name}" for name in NAMES for k in ("number", "weight", "excess")
    ])}
    _, cuts, _ = study.groups(h)
    bins = np.minimum((a * 40).astype(int), 39)
    group = np.searchsorted(cuts, bins, side="left")
    num = np.bincount(group, minlength=len(cuts) + 1)
    keep = np.flatnonzero(num >= 0.03 * N)
    result["groups"] = len(keep)
    assert len(keep) == len(study.present(h))
    if len(keep) != 3:
        return result
    local = temp + sw.Q * (a.mean() - a)
    weight = np.maximum(0., 1 - sw.K * (local - sw.TOPT)**2)
    total = np.bincount(group, weights=weight, minlength=len(num))
    means = total[keep] / num[keep]
    excess = total / total.sum() - num / N
    assert abs(excess.sum()) < 1e-12
    assert np.isclose(total.sum(), weight.sum())
    best = np.flatnonzero(means == means.max())
    result["winner"] = NAMES[best[0]] if len(best) == 1 else "tie"
    # Only the common temperature is set to the optimum for this rescore.
    fixed_local = sw.TOPT + sw.Q * (a.mean() - a)
    fixed_weight = np.maximum(0., 1 - sw.K * (fixed_local - sw.TOPT)**2)
    fixed_total = np.bincount(group, weights=fixed_weight, minlength=len(num))
    fixed_means = fixed_total[keep] / num[keep]
    fixed = np.flatnonzero(fixed_means == fixed_means.max())
    result["fixed_winner"] = NAMES[fixed[0]] if len(fixed) == 1 else "tie"
    for j, (name, i) in enumerate(zip(NAMES, keep)):
        result[f"number_{name}"] = num[i]
        result[f"weight_{name}"] = means[j]
        result[f"excess_{name}"] = excess[i]
    return result


def digest(hist, means):
    return hashlib.sha256(hist.tobytes() + means.tobytes()).hexdigest()


def replay(seed):
    m, h, spread = 2, 3, 1.54
    light, held = schedule(3, m, h, spread, seed)
    rng = np.random.default_rng([288, 171217, 3, 841, seed])
    daisies = np.full(N, sw.OPT)
    hist = np.empty((LAST, 40), np.uint16)
    means = np.empty(LAST)
    rows = []
    start = STEPS - LAST
    history = np.empty(3)
    assert start % (h + m) == 0
    for t, L in enumerate(light):
        if start - 3 <= t < start:
            history[t - start + 3] = daisies.mean()
        if t >= start:
            j = t - start
            hist[j] = histogram(daisies, 40)
            means[j] = daisies.mean()
            phase = t % (h + m)
            if phase in (0, h - 1):
                previous = held[t - phase - m - 1]
                assert previous >= 0 and held[t] >= 0
                temp = (sw.S * L * (1 - means[j]) / sw.SIG)**.25
                row = dict(seed=seed, t=t, reading=phase + 1, previous=previous,
                           level=held[t], albedo=means[j], temperature=temp)
                rows.append(dict(**row, **measure(daisies, temp, hist[j])))
        measured = sw.update(daisies, L, rng, True)
        assert measured is not None
        if t >= start and phase in (0, h - 1):
            assert measured == temp
    assert len(rows) == LAST * 2 // (h + m)
    return rows, digest(hist, means), history


def execute(path, workers):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    before = []
    with ProcessPoolExecutor(workers) as pool, \
         gzip.GzipFile(filename=str(path), mode="xb", mtime=0) as zipped, \
         io.TextIOWrapper(zipped) as fp:
        for i, (rows, key, history) in enumerate(pool.map(replay, range(1001, 1049))):
            if not i:
                writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            hashes[rows[0]["seed"]] = key
            before.append([rows[0]["seed"], *history])
    np.savetxt(path.parent / "preceding.csv", before, fmt=["%d", "%.17g", "%.17g", "%.17g"],
               header="seed,minus3,minus2,minus1", comments="", delimiter=",")
    path.with_suffix(".sha256").write_text("".join(
        f"{value}  {seed}\n" for seed, value in hashes.items()
    ))
    print("Replayed", len(hashes), "uninterrupted histories")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    execute(args.output, args.workers)
