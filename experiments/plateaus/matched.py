"""Change the planetary term alone in copies of the same population.

All adults retain the offset q(A0-a). Temperature used for assessment
always comes from the current population, including in the reference arm.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from step import END, LIGHT, SEEDS, UPDATES, WARM, rng_for, s, temperature
from measure import w1

CENSUS = 5 * UPDATES
NBIN = 200
FINAL = END * UPDATES


def paired(seed):
    a0 = np.full(s.N, s.OPT)
    source = rng_for(seed)
    for _ in range(WARM * UPDATES):
        if s.update(a0, s.L0, source, True) is None:
            raise RuntimeError("Missed preparation")
    rows = []
    output = dict(initial=np.array([a0.mean(), a0.std()]))
    for sign, factor in LIGHT.items():
        L = s.L0 * factor
        for arm in ("live", "gray"):
            a = a0.copy()
            rng = np.random.default_rng([288, 19, 12, 1200, seed])
            temperature_error = np.empty(FINAL + 1)
            width = np.empty(1 + FINAL // CENSUS)
            bins = np.zeros((2, NBIN), dtype=np.int32)
            A = np.empty_like(temperature_error)
            for t in range(FINAL + 1):
                A[t] = a.mean()
                T = temperature(A[t], L)
                temperature_error[t] = T - s.TOPT
                if t % CENSUS == 0:
                    width[t // CENSUS] = a.std()
                    if t > 2000 * UPDATES:
                        i = int(t > 3000 * UPDATES)
                        bins[i] += np.bincount(
                            np.minimum((a * NBIN).astype(int), NBIN - 1), minlength=NBIN
                        ).astype(np.int32)
                if t == FINAL:
                    break
                seen = T if arm == "live" else temperature(s.OPT, L)
                local = seen + s.Q * (s.OPT - a)
                w = np.maximum(0.0, 1.0 - s.K * (local - s.TOPT) ** 2)
                if w.sum() < 1.0e-9:
                    raise RuntimeError(f"No parent for {seed}, {sign}, {arm}, {t}")
                vac = rng.choice(s.N, s.D, replace=False)
                parents = rng.choice(s.N, s.D, p=w / w.sum())
                a[vac] = np.clip(a[parents] + rng.normal(0, s.MUT, s.D), 0.0, 1.0)
            halves = np.flatnonzero(abs(temperature_error) <= 0.5 * abs(temperature_error[0]))
            late = slice(3000 * UPDATES + CENSUS, None, CENSUS)
            key = sign + "_" + arm
            output[key + "_counts"] = bins
            output[key + "_width"] = width
            output[key + "_albedo"] = A[::CENSUS]
            output[key + "_early"] = temperature_error[:3001]
            p = bins / bins.sum(axis=-1, keepdims=True)
            rows.append(
                dict(
                    seed=seed,
                    sign=sign,
                    arm=arm,
                    initial=temperature_error[0],
                    first_half=halves[0] if len(halves) else np.nan,
                    e100=temperature_error[100],
                    mean=A[late].mean(),
                    sd=width[-200:].mean(),
                    error=temperature_error[late].mean(),
                    rms=np.mean(temperature_error[late] ** 2) ** 0.5,
                    distance=w1(p[0], p[1]),
                )
            )
    return rows, output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records, arrays = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (entry, detail) in enumerate(pool.map(paired, range(SEEDS))):
            records.extend(entry)
            arrays.append(detail)
            print(i, "done", flush=True)
    group = {k: np.stack([b[k] for b in arrays]) for k in arrays[0]}
    with (args.out / "matched.npz").open("xb") as file:
        np.savez_compressed(file, **group)
    df = pd.DataFrame(records)
    df.to_csv(args.out / "matched.csv", index=False, mode="x")
    print(df.groupby(["arm", "sign"]).median().to_string())


if __name__ == "__main__":
    main()
