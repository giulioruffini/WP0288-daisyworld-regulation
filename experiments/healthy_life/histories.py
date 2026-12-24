"""Follow the terms of Equation S41 along the 83 completed gradual histories of Figure 2.

python3 histories.py --out DIR [--workers 4]

The histories come from src/daisyworld/switch.py. Reading them changes nothing. The
living surface and a fixed gray surface receive the same light. The averages cover
the last 18 cycles.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import pandas as pd

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src" / "daisyworld"))
from planet import GRAY, GROWTH, HEATING, N, OPTIMUM, RAMP, temperature


def terms(shade, light):
    albedo = shade.mean()
    T = temperature(albedo, light)
    square = (T + HEATING * (albedo - shade) - OPTIMUM)**2
    return ((T - OPTIMUM)**2, shade.var(), np.maximum(0, GROWTH * square - 1).mean(),
            np.maximum(0, 1 - GROWTH * square).mean())


def history(seed):
    import switch
    shades = []

    def observe(j, shade):
        if j >= RAMP:
            shades.append(shade.copy())
    final, light, *_ = switch.start(seed, "gradual", identical=True, observe=observe)
    if final is None:
        return []
    light = light[RAMP:]
    gray = np.full(N, GRAY)
    rows = []
    for surface, record in (("living", [terms(a, x) for a, x in zip(shades, light, strict=True)]),
                            ("gray", [terms(gray, x) for x in light])):
        E2, variance, clip, weight = np.mean(record, 0)
        rows.append(dict(seed=seed, surface=surface, E2=E2, variance=variance, clip=clip, weight=weight))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame([row for rows in pool.map(history, range(7, 107)) for row in rows])
    table.to_csv(args.out / "histories.csv", index=False, float_format="%.8g")
    print(table.groupby("surface").agg(["median", "size"]).drop(columns="seed").to_string())
