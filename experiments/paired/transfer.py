"""Transfer tests of paired populations at equal initial albedo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[2] / "src" / "daisyworld"
sys.path.insert(0, str(CODE))
from binary import load_csv, temperature
from rechallenge import match_mean
from switch import L0, N, OPT, TOPT, update, write_csv

DATA = CODE / "data"
HISTORIES = ("gradual", "weather")
PROBES = ("dim", "bright", "steady")
N_DRAWS = 16


def pairs():
    metadata = {(int(r["seed"]), r["arm"]): r
                for r in load_csv(DATA / "founders.csv") if r["founder"] == "identical"}
    reference = {(int(r["seed"]), int(r["matched"])): r
                 for r in load_csv(DATA / "gray/rechallenge.csv")
                 if r["history"] == "gradual" and r["arm"] == "constant" and r["generation"] == "3"}
    seeds = sorted(s for s, h in metadata if h == "gradual")
    assert len(seeds) == 100
    with np.load(DATA / "founders.npz") as archive:
        for seed in seeds:
            assert metadata[seed, "weather"]["complete"] == "1"
            if metadata[seed, "gradual"]["complete"] == "0":
                continue
            starts = {}
            for history in HISTORIES:
                a = archive[f"identical_{history}_{seed}_population"].copy()
                assert len(a) == N
                row = metadata[seed, history]
                assert int(row["steps"]) == 1380
                assert (a.mean(), a.std()) == (float(row["mean"]), float(row["sd"]))
                rng = np.random.default_rng([288, seed, 202])
                for _ in range(3):
                    t = update(a, L0, rng, True)
                    if t is None:
                        raise RuntimeError(f"Loss during preparation: {seed}, {history}")
                starts[history, 0] = a
                starts[history, 1], _ = match_mean(a)
                for m in (0, 1):
                    x = starts[history, m]
                    if history == "gradual":
                        ref = reference[seed, m]
                        assert abs(x.mean() - float(ref["mean"])) < 1e-12
                        assert abs(x.std() - float(ref["sd"])) < 1e-12
                    if m:
                        assert abs(x.mean() - OPT) < 1e-12
            yield seed, starts


def one_seed(job):
    seed, starts = job
    magnitudes = np.random.default_rng([288, seed, 4711]).uniform(.08, .16, N_DRAWS)
    rows = []
    for j, magnitude in enumerate(magnitudes):
        for probe, delta in zip(PROBES, (-magnitude, magnitude, 0.)):
            light = L0*(1 + delta)
            for (history, matched), initial in starts.items():
                a = initial.copy()
                rng = np.random.default_rng([288, seed, 4712, j])
                readings = []
                for _ in range(10):
                    t = update(a, light, rng, False)
                    if t is None:
                        break
                    readings.append(t)
                if readings:
                    assert abs(readings[0] - temperature(initial.mean(), light)) < 1e-10
                    if matched:
                        assert abs(readings[0] - TOPT*(1+delta)**.25) < 1e-10
                rows.append(dict(seed=seed, draw=j, probe=probe, change=delta, history=history,
                                 matched=matched, mean=initial.mean(), sd=initial.std(),
                                 completed=len(readings), first=readings[0] if readings else "",
                                 tenth=readings[-1] if len(readings) == 10 else ""))
    return rows


def summarize(rows, output):
    counts = [r for r in rows if r["completed"] < 10]
    print(f"{len(rows)} trials, {len(counts)} failed")
    if counts:
        raise RuntimeError("Inspect incomplete trials in trials.csv.gz before summarizing")
    groups = {}
    for r in rows:
        key = r["matched"], r["seed"], r["history"]
        groups.setdefault(key, {}).setdefault(r["probe"], []).append(r["tenth"] - TOPT)
    seeds = sorted({key[1] for key in groups})
    assert len(seeds) == 83 and len(rows) == 83*2*2*3*N_DRAWS
    summary = []
    for matched in (1, 0):
        for probe in ("changed", *PROBES):
            pairs_of_errors = []
            for seed in seeds:
                errors = []
                for history in HISTORIES:
                    group = groups[matched, seed, history]
                    assert all(len(group[p]) == N_DRAWS for p in PROBES)
                    selected = group["dim"] + group["bright"] if probe == "changed" else group[probe]
                    errors.append(float(np.sqrt(np.mean(np.square(selected)))))
                pairs_of_errors.append(errors)
                summary.append(dict(matched=matched, probe=probe, seed=seed,
                                    gradual_rms=errors[0], weather_rms=errors[1]))
            g, w = np.array(pairs_of_errors).T
            print(f"{matched} {probe:7} medians {np.median(g):.5f} {np.median(w):.5f} K, "
                  f"gradual wins {sum(g<w)}, weather wins {sum(w<g)}, "
                  f"median paired difference {np.median(w-g):.5f} K")
    write_csv(output / "seeds.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for batch in pool.map(one_seed, pairs()) for r in batch]
    with (args.out / "trials.csv.gz").open("xb") as f, gzip.GzipFile(
            filename="", mode="wb", fileobj=f, mtime=0) as stream, io.TextIOWrapper(
            stream, encoding="utf-8", newline="") as text:
        writer = csv.DictWriter(text, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, args.out)


if __name__ == "__main__":
    main()
