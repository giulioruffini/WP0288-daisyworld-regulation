"""Relate the width at mutation and selection balance to the first response."""

from pathlib import Path
import argparse
import numpy as np
from scipy.special import ndtr
import pandas as pd
from step import LIGHT, s, temperature
from balance import grid, solve, score


def child(a):
    """Mean shade after Gaussian mutation with clipping at zero and one."""
    low, high = -a / s.MUT, (1 - a) / s.MUT
    delta = (np.exp(-0.5 * low**2) - np.exp(-0.5 * high**2)) / np.sqrt(2 * np.pi)
    return a * (ndtr(high) - ndtr(low)) + s.MUT * delta + ndtr(-high)


def slope(x, p, level, arm):
    A = x @ p
    T = temperature(A, level)
    if arm == "coupled":
        Ti = T + s.Q * (A - x)
        rate = 1.0
    else:
        Ti = temperature(x, level)
        rate = Ti / T
    w = score(x, A, level, arm)
    wp = -2 * s.K * (Ti - s.TOPT) * rate * (w > 0.0)
    r = s.D / s.N
    offspring = child(x)
    average = (p * w) @ offspring / (p @ w)
    derivative = r * (p * wp) @ (offspring - average) / (p @ w)

    def gain(delta):
        # The same population experiences an input chosen to change
        # physical temperature by delta kelvin before replacement.
        L = level * ((T + delta) / T) ** 4
        weights = score(x, A, L, arm)
        return r * ((p * weights) @ offspring / (p @ weights) - A)

    fd = (gain(0.0001) - gain(-0.0001)) / 0.0002
    assert abs(fd - derivative) < 1.0e-10
    return derivative, fd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    opt = parser.parse_args()
    rows = []
    for cells in (1000, 2000, 4000):
        x, K = grid(cells)
        for tag, factor in dict(mean=1.0, **LIGHT).items():
            level = s.L0 * factor
            for arm in ("coupled", "isolated"):
                res, p = solve(x, K, level, arm)
                g = s.Q if arm == "coupled" else s.TOPT / (4 * (1 - res["target"]))
                var = s.MUT / (g * np.sqrt(2 * s.K))
                approx = (s.D / s.N) * s.MUT * np.sqrt(2 * s.K)
                derivative, fd = slope(x, p, level, arm)
                rows.append(
                    dict(
                        cells=cells,
                        arm=arm,
                        sign=tag,
                        local_slope=g,
                        mean=res["mean"],
                        sd=res["sd"],
                        predicted_sd=np.sqrt(var),
                        gain=derivative,
                        finite_difference=fd,
                        leading_gain=approx,
                        correction=derivative * s.TOPT / (4 * (1 - res["target"])),
                    )
                )
    t = pd.DataFrame(rows)
    t.to_csv(opt.out, index=False, mode="x")
    print(t[t.cells == 4000].round(8).to_string(index=False))


if __name__ == "__main__":
    main()
