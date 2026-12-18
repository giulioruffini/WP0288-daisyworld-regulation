"""Fresh, paired histories for the amplitude comparison chosen after the first runs.

Original seeds 0 to 11 motivated this follow-up. At equal RMS variation, a single
20-lifetime period produced a sustained split under shade reflection. Repeat the
two original signals and the single sinusoid matched in RMS with seeds 12 to 35.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np
import hybrid as h

FRESH = range(12, 36)
SIGNALS = ("both_0", "slow_rms", "slow_peak")

SIZE_EDGES = np.geomspace(h.p.LOW, h.p.HIGH, 31)
SHADE_EDGES = np.linspace(0, 1, 41)


def final_profile(job):
    """Count the adults immediately after the final replacement."""
    row, a, m = h.run(job, return_state=True)
    return row, np.histogram(m, SIZE_EDGES)[0], np.histogram(a, SHADE_EDGES)[0]


def generate(path, workers, profiles=None):
    if profiles is not None and (profiles.exists() or path == profiles):
        raise FileExistsError(profiles)
    saved = []
    jobs = [(wave, "reflect", seed, None) for seed in FRESH for wave in SIGNALS]
    with path.open("x", newline="") as f, ProcessPoolExecutor(workers) as pool:
        out = csv.DictWriter(f, fieldnames=h.FIELDS, lineterminator="\n")
        out.writeheader()
        for i, (row, size, shade) in enumerate(pool.map(final_profile, jobs), 1):
            saved.append((size, shade))
            out.writerow(row)
            if i % 12 == 0:
                f.flush()
                print(i, "histories", flush=True)
    if profiles is not None:
        sizes, shades = zip(*saved, strict=True)
        with profiles.open("xb") as target:
            np.savez_compressed(target, sizes=np.stack(sizes), shades=np.stack(shades),
                                seeds=np.array([j[2] for j in jobs]),
                                waves=np.array([j[0] for j in jobs]))


def check(rows):
    assert [(int(r["seed"]), r["wave"]) for r in rows] == [(s, w) for s in FRESH for w in SIGNALS]
    assert not set(FRESH) & set(h.p.SEEDS)
    for r in rows:
        assert r["rule"] == "reflect" and not r["fixed"]
        assert bool(int(r["skipped"])) == bool(int(r["first_miss"]))
        assert abs(sum(float(r[k]) for k in h.TERMS) - np.log(float(r["geometric"])/h.p.START)) < 1e-10
        assert 0 <= float(r["min_period"]) <= float(r["both"]) <= float(r["trough"]) <= 1
        assert abs(float(r["light_rms"]) - (.25 if r["wave"] != "slow_peak" else .5/np.sqrt(2.))) < 1e-12
    print("history complete all24 sustained median_time median_separated median_error_K")
    for wave in SIGNALS:
        ok = [r for r in rows if r["wave"] == wave and not int(r["skipped"])]
        print(wave, len(ok), sum(int(r["full"]) for r in ok),
              sum(float(r["both"]) >= .90 for r in ok),
              *(round(np.median([float(r[k]) for r in ok]), 4) if ok else "-"
                for k in ("both", "separated", "error")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--profiles", type=Path, help="Also write final shade and mutation-size counts during --run.")
    cmd = cli.parse_args()
    if cmd.profiles is not None and not cmd.run:
        cli.error("--profiles requires --run")
    if cmd.run:
        generate(cmd.file, cmd.workers, cmd.profiles)
    check(h.read(cmd.file))
