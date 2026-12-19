"""Independent deterministic mutation and selection balance for a fixed light.

Divide the interior into equal cells and retain separate masses at 0 and 1.
For a proposed population mean find the stationary normalized distribution
by solving a positive linear eigenproblem. Then require that mean to agree
with the distribution. No simulation snapshots are used to find the root.
"""

from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags, csr_matrix, bmat
from scipy.sparse.linalg import eigs
from scipy.special import ndtr

from step import ARMS, LIGHT, s, temperature


def grid(n):
    inner = (np.arange(n) + 0.5) / n
    x = np.r_[0.0, inner, 1.0]
    sd = s.MUT
    # Conditional transition probabilities from each parent (a column).
    limit = min(int(np.ceil(9 * sd * n)) + 1, n - 1)
    offsets = np.arange(-limit, limit + 1)
    distance = np.abs(offsets)
    prob = ndtr((0.5 - distance) / (sd * n)) - ndtr((-0.5 - distance) / (sd * n))
    middle = diags(prob, offsets, shape=(n, n), format="csr")
    edge = ndtr(-inner / sd)
    side = np.diff(ndtr(np.arange(n + 1) / (sd * n)))
    K = bmat(
        [
            [csr_matrix([[0.5]]), csr_matrix(edge[None, :]), csr_matrix((1, 1))],
            [csr_matrix(side[:, None]), middle, csr_matrix(side[::-1, None])],
            [csr_matrix((1, 1)), csr_matrix(edge[None, ::-1]), csr_matrix([[0.5]])],
        ],
        format="csc",
    )
    assert abs(np.asarray(K.sum(axis=0)).ravel() - 1).max() < 5e-14
    return x, K


def score(x, A, level, arm):
    t = temperature(A, level) if arm == "coupled" else temperature(s.OPT, level)
    center = s.OPT if arm == "private" else A
    Ti = temperature(x, level) if arm == "isolated" else t + s.Q * (center - x)
    return np.maximum(0.0, 1 - s.K * (Ti - s.TOPT) ** 2)


def solve(x, K, level, arm):
    def normalized(A):
        w = score(x, A, level, arm)
        assert w.max() > 0
        operator = K @ diags(w, format="csc")
        _, p = eigs(operator, k=1, which="LR", tol=1e-13, maxiter=10000, ncv=36, v0=np.ones(len(x)))
        p = p[:, 0].real
        p /= p.sum()
        assert p.min() > -1.0e-10
        p = p.clip(min=0.0)
        return p / p.sum()

    target = s.gray_albedo(level)
    if arm in ("isolated", "private"):
        p = normalized(target)
    else:

        def mismatch(A):
            return normalized(A) @ x - A

        # The bracket selects the root approached from gray. This is
        # neither a uniqueness proof nor a test of dynamical stability.
        if arm == "coupled":
            bracket = target - 0.026, target + 0.026
        elif level > s.L0:
            bracket = 0.85, 1.0
        elif level < s.L0:
            bracket = 0.0, 0.15
        else:
            raise ValueError("No restored mean in the reference at mean light")
        A = brentq(mismatch, *bracket, xtol=2e-13)
        p = normalized(A)
        assert abs(p @ x - A) < 1.0e-10
    mean = p @ x
    w = score(x, mean, level, arm)
    residual = np.sum(abs(K @ (p * w) / (w @ p) - p))
    assert residual < 1e-9, residual
    return dict(
        cells=len(x) - 2,
        arm=arm,
        irradiance=level,
        target=target,
        mean=mean,
        sd=(p @ (x - mean) ** 2) ** 0.5,
        dark=p[0],
        white=p[-1],
        error=temperature(mean, level) - s.TOPT,
        mean_weight=w @ p,
        residual=residual,
    ), p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cells", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    arrays = {}
    for cells in args.cells:
        x, K = grid(cells)
        arrays[f"x_{cells}"] = x
        for sign, value in LIGHT.items():
            for arm in ARMS:
                row, p = solve(x, K, value * s.L0, arm)
                rows.append(row)
                arrays[f"{arm}_{sign}_{cells}"] = p
                print(
                    cells,
                    arm,
                    sign,
                    *[round(row[t], 6) for t in ("mean", "sd", "error", "dark", "white")],
                    flush=True,
                )
    with (args.out / "balance.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out / "balance.npz", **arrays)


if __name__ == "__main__":
    main()
