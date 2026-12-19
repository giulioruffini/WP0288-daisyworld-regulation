"""Continue the smooth trials at fixed amplitude and the main gradual histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import time

import numpy as np
from step import ARMS, SEEDS, rng_for, s, temperature, update

RAMP, BLOCK = 4000, 4000
NBLOCK = 10
PHASE = 20
BINS = 100
EXTRA = 1200


def smooth(job):
    out, amp, period, arm, seed = job
    t = np.arange(RAMP + NBLOCK * BLOCK)
    if amp == 12:
        rng = rng_for(seed)
        L = s.L0 + 0.12 * s.L0 * np.minimum(1.0, t / RAMP) * np.sin(
            2 * np.pi * (t % period) / period
        )
    else:
        rng = np.random.default_rng([290, 1219, seed])
        L = (
            s.L0 * 0.5 * np.minimum(1.0, t / RAMP) * np.sin(2 * np.pi * (t % period) / period)
            + s.L0
        )
    a = np.full(s.N, s.OPT)
    assert BLOCK % period == 0 and period % PHASE == 0
    bins = np.zeros((NBLOCK, PHASE, BINS), dtype=np.int32)
    block = []
    error = np.empty(BLOCK)
    for i, light in enumerate(L):
        if i >= RAMP:
            b, j = divmod(i - RAMP, BLOCK)
            error[j] = temperature(a.mean(), light) - s.TOPT
            if j % (period // PHASE) == 0:
                phase = (j % period) // (period // PHASE)
                bins[b, phase] += np.bincount(
                    np.minimum((a * BINS).astype(int), BINS - 1), minlength=BINS
                )
        if not update(a, light, rng, arm):
            nsteps = i
            break
        if i >= RAMP and j + 1 == BLOCK:
            block.append((np.mean(error**2) ** 0.5, a.mean(), a.std(), s.distribution(a)[0]))
    else:
        nsteps = len(L)
    name = f"smooth_{amp}_{period}_{arm}_{seed:02}"
    with (out / (name + ".npz")).open("xb") as f:
        np.savez_compressed(f, steps=nsteps, blocks=np.array(block), bins=bins[: len(block)])
    return name, nsteps


def noisy(job):
    out, seed, history = job
    with np.load(Path(s.__file__).resolve().parent / "data" / "founders.npz") as archive:
        a0 = archive[f"identical_{history}_{seed}_population"]
    # Reconstruct the last weather term using exactly the original initialization.
    base = np.random.default_rng(seed)
    base.normal(s.OPT, 0.02, s.N)
    tail = s.weather(base.normal(0.0, 1.0, 46 * s.PERIOD), None)[-1]
    n = EXTRA * s.PERIOD
    stream = np.random.default_rng([288, seed, 201])
    eta = s.weather(stream.standard_normal(n), tail)
    levels = s.L0 + s.AMP * np.sin(2 * np.pi * np.arange(n) / s.PERIOD)
    arrays = {}
    for kind in ("continued", "clean"):
        a = a0.copy()
        rng = np.random.default_rng([288, seed, 202])
        light = (1.0 + eta) * levels if kind == "continued" else levels
        trace = []
        error = np.empty(s.PERIOD)
        stop = n
        for t, L in enumerate(light):
            T = s.update(a, L, rng, True)
            if T is None:
                stop = t
                break
            if t + 1 == s.LENGTH:
                arrays[kind + "_at120"] = np.array([a.mean(), a.std(), s.distribution(a)[0]])
            j = t % s.PERIOD
            error[j] = T - s.TOPT
            if j + 1 == s.PERIOD:
                trace.append((np.mean(error**2) ** 0.5, a.mean(), a.std(), s.distribution(a)[0]))
        arrays[kind] = np.asarray(trace).reshape(-1, 4)
        arrays[kind + "_updates"] = stop
        arrays[kind + "_level"] = light[stop] if stop < n else np.nan
    name = f"main_{history}_{seed:03}"
    with (out / (name + ".npz")).open("xb") as f:
        np.savez_compressed(f, **arrays)
    return name, arrays["continued_updates"], arrays["clean_updates"]


def run(job):
    return noisy(job) if len(job) == 3 else smooth(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--study", choices=("both", "main", "periods"), default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = []
    if args.study != "main":
        for seed in range(SEEDS):
            jobs.extend(
                (args.out, 50, period, arm, seed) for period, arm in product((40, 1000), ARMS[:2])
            )
            jobs.extend((args.out, 12, 1000, arm, seed) for arm in ARMS)
    if args.study != "periods":
        filename = Path(s.__file__).resolve().parent / "data" / "founders.npz"
        with np.load(filename) as archive:
            keep = [
                (seed, history)
                for seed in range(7, 107)
                for history in ("gradual", "late")
                if f"identical_{history}_{seed}_population" in archive
            ]
        assert len(keep) == 108 and sum(name == "gradual" for _, name in keep) == 83
        jobs.extend((args.out, seed, name) for seed, name in keep)
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as executor:
        for i, future in enumerate(as_completed([executor.submit(run, j) for j in jobs]), 1):
            print(i, future.result(), round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    main()
