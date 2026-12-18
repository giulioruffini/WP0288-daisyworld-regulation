"""Evaluate the original replacement model on shuffled blocks of light levels."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import csv
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"checks"/"dwell_states"
sys.path.insert(0, str(OLD))
import search
from search import study, switch as sw

N, STEPS, RISE, LAST = sw.N, search.LENGTH, search.RISE, search.LATE
BASE = sw.L0
MOVES = (1, 2, 3, 4, 5, 7)
HOLDS = (4, 6, 8, 10, 12, 16, 20, 30)
DELTAS = (7, 8, 9, 10, 11, 12)


def width(m, d):
    return (1.+d/sw.TOPT)**(4*(m+1))


def schedule(n, m, h, R, seed):
    positions, levels = search.sequence(n, h, m, np.random.default_rng([288, 171217, n, 840, seed]))
    power = positions*np.minimum(1., np.arange(STEPS)/RISE)
    light = BASE*(R**(1./(n-1)))**power
    return light, levels


def histogram(a, b):
    return np.bincount(np.minimum((a*b).astype(int), b-1), minlength=b)


def count_histograms(x):
    return np.array([len(study.present(h)) for h in x], dtype=np.int16)


def simulate(job):
    n, m, h, R, seed, q, detail, pause = job
    light, levels = schedule(n, m, h, R, seed)
    rng = np.random.default_rng([288, 171217, n, 841, seed])
    a = np.full(N, sw.OPT)
    bins = (30, 40, 60) if detail else (40,)
    hist = {b:np.empty((LAST, b), np.uint16) for b in bins}
    A = np.empty(LAST)
    first = STEPS
    misses = 0
    for t, L in enumerate(light):
        if t >= STEPS-LAST:
            j = t+LAST-STEPS
            A[j] = a.mean()
            for b in bins:
                hist[b][j] = histogram(a, b)
        if sw.update(a, L, rng, True, offset=q) is None:
            first = min(first, t)
            misses += 1
            if not pause:
                break
    row = dict(levels=n, move=m, hold=h, spread=R, q=q, seed=seed,
             d=sw.TOPT*(R**(1./(4*(m+1)))-1.), first_miss=first, continuous=int(first == STEPS),
             missed=misses if pause or not misses else "")
    measured = bool(pause or not misses)
    for b in bins:
        g = count_histograms(hist[b]) if measured else np.empty(0)
        row[f"usual{b}"] = int(np.bincount(g).argmax()) if measured else ""
        row[f"time{b}"] = int((g == n).sum()) if measured else ""
    if detail:
        hd = levels[-LAST:]
        k = np.nonzero((hd[:-1] >= 0)&(hd[1:] == -1))[0]
        half = len(k)//2
        if measured:
            ref = np.array([A[k[:half]][hd[k[:half]] == i].mean() for i in range(n)])
            guess = abs(A[k[half:], None]-ref).argmin(axis=1)
            row.update(identified=int((guess == hd[k[half:]]).sum()), tests=len(guess))
        else:
            row.update(identified="", tests="")
    if detail and measured:
        return row, (hist[40], A)
    return row, None


def execute(jobs, out, workers):
    out.parent.mkdir(exist_ok=True, parents=True)
    file = out.with_suffix(".csv")
    arc = out.with_suffix(".npz")
    if file.exists() or arc.exists() or any(out.parent.glob(out.stem+"-*.npz")):
        raise FileExistsError("Use a new output prefix")
    tick = time.monotonic()
    fields = {}
    with file.open("x", newline="") as fp, ProcessPoolExecutor(workers) as pool:
        for i, (r, z) in enumerate(pool.map(simulate, jobs)):
            if not i:
                writer = csv.DictWriter(fp, fieldnames=r.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            if z is not None:
                fields[str(i)+"_hist"], fields[str(i)+"_mean"] = z
            if i%24 == 23 or i == len(jobs)-1:
                fp.flush()
                print(i+1, "of", len(jobs), "after", int(time.monotonic()-tick), "seconds", flush=True)
    if fields:
        save_records(out, fields, len(jobs))


def save_records(out, fields, size):
    """Keep the per-condition archives small enough for ordinary Git hosting."""
    for start in range(0, size, 384):
        part = out.name if size <= 384 else f"{out.name}-{start // 384 + 1}"
        path = out.parent / (part + ".npz")
        selected_fields = {k: v for k, v in fields.items()
                           if start <= int(k.split("_")[0]) < start + 384}
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path, **selected_fields)


def jobs(name, selection_dir=HERE / "data"):
    if name == "screen":
        return [(3, m, h, width(m, d), s, sw.Q, False, False)
            for m, h, d, s in product(MOVES, HOLDS, DELTAS, range(3))]
    if name == "refine":
        return [(3, m, h, r/100, s, sw.Q, False, False)
            for m, holds, ratios in [(2, range(3, 11), range(144, 157, 2)), (3, range(5, 11), range(156, 167, 2))]
            for h, r, s in product(holds, ratios, range(10, 18))]
    if name == "confirm":
        return [(n, m, h, R, s, sw.Q, True, True)
                for n, m, h, R in selected(selection_dir) for s in range(1001, 1049)]
    if name == "spacing":
        return [(n, 2, 3, 1.54**((n-1)/2), s, sw.Q, True, True)
                for n, s in product((4, 5), range(1001, 1049))]
    if name == "more":
        return [(n, m, h, width(m, d), s, sw.Q, False, True)
                for n, m, h, d, s in product((4, 5), range(1, 6), (1, 2, 3, 4, 6),
                                        (8.5, 9.5, 10, 10.5, 11, 11.5, 12, 13), range(20, 23))]
    if name == "beyond":
        return [(n, m, h, R, s, sw.Q, True, True)
                for n, m, h, R in selected_many(selection_dir) for s in range(2001, 2049)]
    raise KeyError(name)


def selected_many(selection_dir):
    """Rank the four- and five-level trials for each recruitment rule."""
    from collections import defaultdict
    points = defaultdict(list)
    with (selection_dir / "more.csv").open() as fp:
        for record in csv.DictReader(fp):
            n, m, h = map(int, (record["levels"], record["move"], record["hold"]))
            R = float(record["spread"])
            points[n, m, h, R].append((int(record["usual40"]) == n, int(record["time40"]),
                                    int(record["continuous"])))
    assert len(points) == 400 and all(len(p) == 3 for p in points.values())
    def score(key, pause):
        _, _, hold, spread = key
        runs = [(match, time) for match, time, ok in points[key] if pause or ok]
        return sum(a for a, _ in runs), sum(b for _, b in runs), -spread, -hold
    chosen = []
    for n, pause in product((4, 5), (False, True)):
        keys = (k for k in points if k[0] == n)
        chosen.append(max(keys, key=lambda k: score(k, pause)))
    return list(dict.fromkeys(chosen))


def selected(selection_dir):
    """Choose one setting per transition duration strictly from the refinement runs."""
    from collections import defaultdict
    points = defaultdict(list)
    with (selection_dir / "refine.csv").open() as fp:
        for record in csv.DictReader(fp):
            m, h = int(record["move"]), int(record["hold"])
            R = float(record["spread"])
            points[m, h, R].append((int(record["usual40"] == "3"), int(record["time40"] or 0)))
    assert len(points) == 92 and all(len(p) == 8 for p in points.values())
    def score(key):
        _, hold, spread = key
        matches, counts = zip(*points[key])
        return sum(matches), sum(counts), -spread, -hold
    leaders = [max((k for k in points if k[0] == m), key=score) for m in (2, 3)]
    choices = [(n, *leader) for leader in leaders for n in range(2, 6)]
    choices.extend((3, m, h, 1.54) for m, h in product((2, 5), (3, 6, 10)))
    choices.extend([(3, 2, 3, 1.48), (3, 2, 3, 1.60), (3, 5, 10, 1.60)])
    return list(dict.fromkeys(choices))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("screen", "refine", "confirm", "spacing", "more", "beyond"))
    p.add_argument("--selection-dir", type=Path, default=HERE / "data",
                   help="Folder containing refine.csv and more.csv for the two follow-up studies")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    execute(jobs(args.study, args.selection_dir), args.output, args.workers)
