"""One light histogram, three periods. Compare responses in copies with and without mutation."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "src" / "daisyworld"))
import switch as s

BLOCK = 301
NSEED = 16
FREQUENCIES = (1, 5, 10)
NBLOCK = 30
TAIL = 2


def sequence(freq):
    """Use a permutation of the same phases in every block of a given amplitude."""
    phase = (freq * np.arange(BLOCK)) % BLOCK
    np.testing.assert_array_equal(np.sort(phase), np.arange(BLOCK))
    wave = np.sin(2 * np.pi * np.arange(BLOCK) / BLOCK)
    amplitude = 0.4 * np.minimum(1, np.arange(1, NBLOCK + 1) / 10)
    original = s.L0 * (1 + amplitude[:, None] * wave)
    light = original[:, phase]
    np.testing.assert_array_equal(np.sort(light, axis=1), np.sort(original, axis=1))
    return light.ravel()


def probe(a, freq, seed, mutate):
    """Fresh copy, fresh draws paired across treatments. A failed trial is censored at failure."""
    b = a.copy()
    stream = np.random.default_rng([288, 290, BLOCK, seed, 1])
    err = []
    for level in sequence(freq)[-BLOCK:]:
        temperature = s.update(b, level, stream, mutate)
        if temperature is None:
            return len(err), ""
        err.append(temperature - s.TOPT)
    return len(err), float(np.mean(np.square(err)) ** 0.5)


def run(job):
    freq, seed = job
    a = np.full(s.N, s.OPT)
    rng = np.random.default_rng([288, 290, BLOCK, seed])
    light = sequence(freq)
    hist, error, split, variance, center = [], [], [], [], []
    for t, level in enumerate(light):
        if t >= len(light) - TAIL * BLOCK:
            split.append(s.distribution(a)[0] > 0.35)
            variance.append(a.var())
            center.append(a.mean())
        if seed == 0 and t >= len(light) - BLOCK:
            hist.append(np.histogram(a, bins=60, range=(0, 1))[0])
        temperature = s.update(a, level, rng, True)
        if temperature is None:
            raise RuntimeError(f"Exposure stopped at {t} for {job}")
        if t >= len(light) - TAIL * BLOCK:
            error.append(temperature - s.TOPT)
    obs = dict(cycles=freq, seed=seed, steps=len(light),
               rms=float(np.mean(np.square(error)) ** 0.5),
               split_fraction=float(np.mean(split)), mean_variance=float(np.mean(variance)),
               albedo_range=float(np.ptp(center)), final_split=int(s.distribution(a)[0] > 0.35))
    for mode in ("mutation", "exact"):
        steps, rms = probe(a, freq, seed, mode == "mutation")
        obs[mode + "_steps"] = steps
        obs[mode + "_rms"] = rms
    if hist:
        assert np.all(np.sum(hist, axis=1) == s.N)
        return obs, (np.asarray(hist), np.asarray(error)[-BLOCK:])
    return obs, None


def main(folder, workers):
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(f, i) for f in FREQUENCIES for i in range(NSEED)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(run, jobs))
    rows = [obs for obs, _ in result]
    traces = {}
    for obs, pair in result:
        if pair is not None:
            label = str(obs["cycles"])
            traces["hist" + label], traces["error" + label] = pair
    with (folder / "exposure.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (folder / "traces.npz").open("xb") as out:
        np.savez_compressed(out, **traces)
    for f in FREQUENCIES:
        group = [d for d in rows if d["cycles"] == f]
        print(f, "cycles in", BLOCK, "updates")
        for field in ("rms", "split_fraction", "mean_variance", "albedo_range", "final_split",
                      "mutation_steps", "exact_steps"):
            x = np.array([d[field] for d in group])
            print(field, np.round(np.quantile(x, [0, .5, 1]), 6))
            if field.endswith("steps"):
                print("     complete", np.count_nonzero(x == BLOCK), "of", len(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.out, args.workers)
