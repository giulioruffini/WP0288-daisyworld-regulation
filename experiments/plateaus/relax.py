"""Local decay of perturbations to stationary shade frequencies at fixed light.

This is the deterministic, discrete replacement map on a grid. The fixed
point and its derivative are separate from the finite-population sampling.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.linalg import LinearOperator, eigs

from step import ARMS, LIGHT, UPDATES, s, temperature
from balance import grid, score

R = s.D / s.N


def linearize(x, K, p, L, arm):
    A = x @ p
    T = temperature(A, L)
    w = score(x, A, L, arm)
    avg = w @ p
    q = K @ (p * w) / avg
    close = np.max(abs(q - p))
    assert close < 1.0e-9
    if arm == "coupled":
        Ti = T + s.Q * (A - x)
        slope = -T / (4 * (1 - A)) + s.Q
    elif arm == "reference":
        Ti = temperature(s.OPT, L) + s.Q * (A - x)
        slope = s.Q
    else:
        Ti = np.full_like(x, s.TOPT)
        slope = 0.0
    # Warming changes the ranking only where the growth curve is active.
    if slope and np.min(abs(abs(Ti - s.TOPT) - s.K ** (-0.5))) < 1.0e-9:
        raise ValueError("A grid cell lies at a kink of the growth law.")
    weighted = -2 * s.K * (Ti - s.TOPT) * slope * (w > 0) * p

    def advance(y):
        weight = score(x, x @ y, L, arm)
        return (1 - R) * y + R * (K @ (weight * y)) / (weight @ y)

    def J(u):
        # Remove the radial component. The remaining perturbation has zero sum.
        h = u - p * u.sum()
        v = w * h + weighted * (x @ h)
        return (1 - R) * h + R / avg * ((K @ v) - q * v.sum())

    return advance, J


def analyze(x, K, p, L, arm):
    advance, J = linearize(x, K, p, L, arm)
    A = p @ x
    sd = np.sqrt(p @ (x - A) ** 2)
    u = p * np.tanh((x - A) / sd)
    u -= p * u.sum()
    # Check the derivative in an admissible direction in the simplex.
    eps = 1.0e-5
    finite = (advance(p + eps * u) - advance(p - eps * u)) / (2 * eps)
    fd = np.sum(np.abs(finite - J(u)))
    assert fd < 2.0e-8, (arm, L, fd)
    op = LinearOperator(K.shape, matvec=J, dtype=float)
    start = np.random.default_rng(1288).normal(size=len(x))
    ev, vec = eigs(op, k=5, which="LM", ncv=48, tol=1.0e-11, v0=start, maxiter=30000)
    order = np.argsort(-abs(ev))
    ev = ev[order]
    vec = vec[:, order]
    residual = max(np.linalg.norm(J(v) - a * v) for a, v in zip(ev, vec.T))
    assert np.max(abs(vec.sum(axis=0))) < 1.0e-7 and residual < 1.0e-8
    if len(x) == 502:
        # Independent dense diagonalization of the entire derivative.
        full = np.linalg.eigvals(np.column_stack([J(v) for v in np.eye(len(x))]))
        assert abs(abs(full).max() - abs(ev[0])) < 1.0e-9
    rho = abs(ev[0])
    # Test the leading decay against actual nonlinear iteration. Restrict
    # to the support of the numerical stationary distribution and renormalize.
    assert abs(ev[0].imag) < 1.0e-8 and 0 < rho < 1
    d = vec[:, 0].real
    d /= np.linalg.norm(d, ord=1)
    y = (p + 1.0e-5 * d).clip(min=0)
    y /= y.sum()
    horizon = int(np.ceil(-1 / np.log(rho)))
    d0 = np.linalg.norm(y - p, ord=1)
    for _ in range(horizon):
        y = advance(y)
    actual = np.linalg.norm(y - p, ord=1) / d0
    predicted = rho**horizon
    return dict(
        radius=rho,
        lifetimes=-1 / (UPDATES * np.log(rho)),
        second=abs(ev[1]),
        change_mean=abs(x @ d),
        change_width=abs((x - A) ** 2 @ d) / (2 * sd),
        residual=residual,
        fd=fd,
        updates=horizon,
        predicted=predicted,
        observed=actual,
    )


def neutral(x, K):
    # With no selection the transition is linear and light is absent.
    def update(u):
        return (1 - R) * u + R * (K @ u)

    op = LinearOperator(K.shape, matvec=update, dtype=float)
    ev, vec = eigs(
        op,
        k=3,
        which="LM",
        ncv=46,
        tol=1.0e-13,
        maxiter=30000,
        v0=np.random.default_rng(1288).normal(size=len(x)),
    )
    i, j, _ = np.argsort(-abs(ev))
    p = vec[:, i].real
    p /= p.sum()
    assert abs(ev[i] - 1) < 1.0e-11 and abs(ev[j].imag) < 1.0e-10
    assert (
        np.min(p) > 0 and abs(p @ x - 0.5) < 1.0e-8 and np.linalg.norm(update(p) - p, 1) < 1.0e-10
    )
    rho = abs(ev[j])
    return dict(
        cells=len(x) - 2,
        mean=p @ x,
        sd=np.sqrt(p @ (x - 0.5) ** 2),
        dark=p[0],
        light=p[-1],
        radius=rho,
        lifetimes=-1 / (UPDATES * np.log(rho)),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cells", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    args = parser.parse_args()
    outcomes, comparisons = [], []
    with np.load(args.data / "balance.npz") as archived:
        for cells in args.cells:
            x, K = grid(cells)
            np.testing.assert_array_equal(x, archived[f"x_{cells}"])
            comparisons.append(neutral(x, K))
            for sign, factor in LIGHT.items():
                for arm in ARMS:
                    p = archived[f"{arm}_{sign}_{cells}"]
                    result = analyze(x, K, p, s.L0 * factor, arm)
                    print(
                        cells,
                        sign,
                        arm,
                        round(result["lifetimes"], 4),
                        round(result["observed"], 6),
                        round(result["predicted"], 6),
                        flush=True,
                    )
                    outcomes.append(dict(cells=cells, sign=sign, arm=arm, **result))
    target = args.out or args.data / "relax.csv"
    pd.DataFrame(comparisons).to_csv(
        target.with_name(target.stem + "_neutral.csv"), index=False, mode="x"
    )
    pd.DataFrame(outcomes).to_csv(args.out or (args.data / "relax.csv"), index=False, mode="x")


if __name__ == "__main__":
    main()
