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


def generate(path, workers):
    jobs = [(wave, "reflect", seed, None) for seed in FRESH for wave in SIGNALS]
    with path.open("x", newline="") as f, ProcessPoolExecutor(workers) as pool:
        out = csv.DictWriter(f, fieldnames=h.FIELDS, lineterminator="\n")
        out.writeheader()
        for i, row in enumerate(pool.map(h.run, jobs), 1):
            out.writerow(row)
            if i % 12 == 0:
                f.flush()
                print(i, "histories", flush=True)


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
    cmd = cli.parse_args()
    if cmd.run:
        generate(cmd.file, cmd.workers)
    check(h.read(cmd.file))
