"""Reproduce the external inputs of the 46-cycle exposures across math libraries.

Every input is generated from the schedule and seeds, without reading any daisy
population or score. Generate the same NumPy draws first. For the sine and the
tails of the normal distribution, require agreement to floating-point precision
before using the stored last bits. This keeps the original population checksums
meaningful across platforms. No state of a simulated population is replaced.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
from pathlib import Path

import numpy as np


DATA = Path(__file__).parent / "inputs" / "exposure.npz"
N, D, STEPS = 8000, 800, 1380
TAIL = 3.5
STREAMS = tuple((seed, False) for first in (7, 12001, 1931101)
                for seed in range(first, first + 100)) + tuple(
                    (seed, True) for seed in range(1931101, 1931201))


def initial_shades(rng, mean, count):
    """The original Gaussian founder draw rounded the product and sum once."""
    return np.fromiter((math.fma(.02, z, mean) for z in rng.standard_normal(count)),
                       dtype=np.float64, count=count)


@lru_cache(maxsize=1)
def sine():
    """The archived argument advances for 1,380 updates, even at full amplitude."""
    with np.load(DATA, allow_pickle=False) as data:
        saved = data["sine"]
    local = np.sin(2 * np.pi * np.arange(STEPS) / 30)
    np.testing.assert_allclose(local, saved, atol=2e-15, rtol=0., strict=True)
    saved.setflags(write=False)
    return saved


def stream_name(seed, reorder):
    return ("reordered_" if reorder else "exposure_") + str(seed)


def draw_tail(key):
    """Locate large innovations using only the number of draws per replacement."""
    seed, reorder = key
    rng = np.random.default_rng([seed, 18026, STEPS] if reorder else seed)
    if not reorder:
        rng.standard_normal(N + STEPS)
    draws = np.empty((STEPS, D))
    for j in range(STEPS):
        rng.choice(N, D, replace=False)
        rng.random(D)
        draws[j] = rng.standard_normal(D)
    pos = np.flatnonzero(np.abs(draws.ravel()) > TAIL)
    tail = np.empty(pos.size, dtype=[("index", "<i4"), ("z", "<f8")])
    tail["index"], tail["z"] = pos, draws.ravel()[pos]
    return stream_name(*key), tail


@lru_cache(maxsize=32)
def events(seed, reorder):
    with np.load(DATA, allow_pickle=False) as data:
        tail = data[stream_name(seed, reorder)]
    per_step = {}
    for idx, z in tail:
        step, i = divmod(int(idx), D)
        per_step.setdefault(step, []).append((i,z))
    return per_step


def checked_tail(values, records):
    for i, z in records:
        if not abs(values[i] - z) <= 4 * math.ulp(z):
            raise ValueError(f"Unexpected mutation draw at position {i}: {values[i]} vs {z}")
        values[i] = z
    return values


class Mutations:
    """Keep the original generator and count only successful replacements."""

    def __init__(self, rng, seed, reorder=False):
        self.generator = rng
        self.tails = events(seed, reorder)
        self.step = 0

    def choice(self, *args, **kwargs):
        return self.generator.choice(*args, **kwargs)

    def random(self, *args, **kwargs):
        return self.generator.random(*args, **kwargs)

    def uniform(self, *args, **kwargs):
        return self.generator.uniform(*args, **kwargs)

    def standard_normal(self, size):
        if size != D or self.step >= STEPS:
            raise ValueError(f"Unexpected draw schedule: {self.step}, {size}")
        z = self.generator.standard_normal(D)
        records = self.tails.get(self.step, ())
        self.step += 1
        return checked_tail(z, records)

    def normal(self, loc, scale, size):
        if loc != 0:
            raise ValueError("Mutation increments must have zero mean")
        return scale * self.standard_normal(size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write new reference inputs to a new file")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        tails = dict(pool.map(draw_tail, STREAMS))
    if args.out:
        with args.out.open("xb") as stream:
            np.savez_compressed(stream, sine=np.sin(2*np.pi*np.arange(STEPS)/30), **tails)
    else:
        sine()
        with np.load(DATA, allow_pickle=False) as data:
            if set(data.files) != set(tails) | {"sine"}:
                raise ValueError("Wrong set of input streams")
            for key, actual in tails.items():
                saved = data[key]
                np.testing.assert_array_equal(saved["index"], actual["index"], strict=True)
                np.testing.assert_array_max_ulp(saved["z"], actual["z"], maxulp=4)
    print(f"{len(tails)} streams, {len(tails)*STEPS*D:,} draws, "
          f"{sum(map(len,tails.values())):,} tail values.")


if __name__ == "__main__":
    main()
