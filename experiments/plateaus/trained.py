"""Follow the same steps on the shared planet with two groups already present."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from step import END, LIGHT, SEEDS, s, record, temperature
from rechallenge import match_mean


def prepare(seed):
    archive = Path(s.__file__).resolve().parent / "data" / "founders.npz"
    with np.load(archive) as z:
        a = z[f"identical_gradual_{seed}_population"]
    prep = np.random.default_rng([288, seed, 4911])
    for _ in range(10):
        assert s.update(a, s.L0, prep, False) is not None
    b, factor = match_mean(a)
    assert abs(b.mean() - s.OPT) < 1e-12
    return b, factor


def single(job):
    ix, seed, out = job
    a, factor = prepare(seed)
    ans = dict(seed=seed, scale=factor)
    for sign, value in LIGHT.items():

        def generator():
            return np.random.default_rng([288, 19, 12, 1200, ix])

        level = s.L0 * value
        trace = record(a.copy(), level, generator(), "coupled", END)
        x, rng = a.copy(), generator()
        fast = []
        for j in range(21):
            fast.append(temperature(x.mean(), level) - s.TOPT)
            if j < 20:
                assert s.update(x, level, rng, True) is not None
        trace["fast"] = np.array(fast)
        np.testing.assert_allclose(
            temperature(trace["early"][:3], level) - s.TOPT,
            trace["fast"][::10],
            rtol=0.0,
            atol=1.0e-11,
        )
        for key, v in trace.items():
            ans[sign + "_" + key] = v
    with (out / f"after_cycles_{ix:02}.npz").open("xb") as f:
        np.savez_compressed(f, **ans)
    return seed, ans["brighter_updates"], ans["dimmer_updates"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    archive = Path(s.__file__).resolve().parent / "data" / "founders.npz"
    with np.load(archive) as z:
        keep = [seed for seed in range(7, 107) if f"identical_gradual_{seed}_population" in z]
    assert len(keep) == 83
    with ProcessPoolExecutor(args.workers) as pool:
        for i, results in enumerate(
            pool.map(single, [(i, s, args.out) for i, s in enumerate(keep[:SEEDS])])
        ):
            print(i, results, flush=True)


if __name__ == "__main__":
    main()
