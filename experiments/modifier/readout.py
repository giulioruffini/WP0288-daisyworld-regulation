"""Test one frozen rule on fresh populations kept in common light after exposure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np
import hybrid as h

FRESH = range(36, 60)
WAVES = ("both_0", "slow_rms", "fast_rms")
TIMES = (0, 10, 100, 600)
CUT = .02590103517365865
FIELDS = ("seed", "wave", "elapsed", "missed", "geometric", "calls_mixed", "both")


def verify_cut():
    original = h.read(Path(__file__).with_name("hybrid.csv"))
    values = {w: [float(r["geometric"]) for r in original if r["wave"] == w and
                  r["rule"] == "reflect" and not r["fixed"]] for w in WAVES[:2]}
    assert all(len(v) == 12 for v in values.values())
    below, above = max(values["slow_rms"]), min(values["both_0"])
    assert below < CUT < above
    assert abs(np.sqrt(below*above) - CUT) < 1e-14


def trial(job):
    wave, seed = job
    exposure, a, m = h.run((wave, "reflect", seed, None), return_state=True)
    missed = exposure["skipped"]
    rng = np.random.default_rng([288, 1218, 602, seed])
    out = []
    for j in range(TIMES[-1] + 1):
        if j in TIMES:
            x = np.log(m)
            z = np.clip((x - np.log(h.p.LOW)) / h.WIDTH, 0., 1.)
            mean = np.exp(x.mean())
            out.append(dict(seed=seed, wave=wave, elapsed=j, missed=missed,
                            geometric=mean, calls_mixed=int(mean > CUT),
                            both=int(h.peaks(z, h.WIDTH, 30)[1])))
        if j == TIMES[-1]:
            break
        A = a.mean()
        temp = (h.sw.S * h.p.L0 * (1 - A) / h.sw.SIG) ** .25
        w = np.maximum(0., 1 - h.sw.K * (temp + h.sw.Q * (A-a) - h.p.TOPT)**2)
        total = w.sum()
        if total < 1e-9:
            missed += 1
            continue
        deaths = rng.choice(h.N, h.D, replace=False)
        parents = rng.choice(h.N, h.D, p=w / total)
        shade = h.robust.bound(a[parents] + rng.normal(0, 1, h.D) * m[parents], "reflect")
        size = np.clip(m[parents] * np.exp(h.p.COPY * rng.normal(0, 1, h.D)), h.p.LOW, h.p.HIGH)
        a[deaths], m[deaths] = shade, size
    assert out[0]["geometric"] == exposure["geometric"]
    return out


def report(rows):
    assert [(int(r["seed"]), r["wave"], int(r["elapsed"])) for r in rows] == [
        (s, w, t) for s in FRESH for w in WAVES for t in TIMES]
    assert all((float(r["geometric"]) > CUT) == bool(int(r["calls_mixed"])) for r in rows)
    print("steady updates, history, completed, classified mixed, two peaks, min/median/max")
    for t in TIMES:
        for wave in WAVES:
            part = [r for r in rows if int(r["elapsed"]) == t and r["wave"] == wave and not int(r["missed"])]
            print(t, wave, len(part), sum(int(r["calls_mixed"]) for r in part),
                  sum(int(r["both"]) for r in part),
                  np.round(np.percentile([float(r["geometric"]) for r in part], [0,50,100]),5) if part else "-")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    cmd = cli.parse_args()
    verify_cut()
    if cmd.run:
        with cmd.file.open("x", newline="") as f, ProcessPoolExecutor(cmd.workers) as pool:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for group in pool.map(trial, [(w, s) for s in FRESH for w in WAVES]):
                writer.writerows(group)
    report(h.read(cmd.file))
