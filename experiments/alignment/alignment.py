"""Test one-vacancy alignment and the effect of replacing every site due for renewal.

Each of the 83 established populations faces a dim and a bright trial.
The value is the negative squared planetary temperature error one update later.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / 'src/daisyworld'
sys.path.insert(0, str(CODE))
import switch as sw

N, M, OPT = sw.N, sw.D, sw.TOPT
ARCHIVE = HERE.parent / 'controls/data/consequence.csv'


def T(a, light):
    return (sw.S * light * (1 - a) / sw.SIG) ** .25


def value(a, light):
    return -(T(a, light) - OPT) ** 2


def slope(a, light):
    t = T(a, light)
    return t * (t - OPT) / (2 * (1 - a))


def check_fingerprint(a, row):
    assert sha256(a.astype('<f8').tobytes()).hexdigest() == row['fingerprint']


def weights(a, u, light, frozen=None):
    """a controls reflection, u controls local cooling. Freeze only the global term."""
    temp = T(a.mean() if frozen is None else frozen, light)
    return np.maximum(0., 1 - sw.K * (temp + sw.Q * (u.mean() - u) - OPT)**2)


def expected_value(a, x, p, light):
    """Enclose the value after all M replacements with a given parent law.

    The cumulants of sums of independent births combine with the moments of
    deaths sampled without replacement. Let h[k] denote the probability
    that k distinct adults are all removed. Center deaths and births at
    their respective means before taking powers to avoid cancellation.
    """
    import math
    A = float(a.mean())
    bmax = A + M/N
    mu = float(p @ x)
    z = ((N-M)*A+M*mu)/N
    t = T(z,light)
    d, b = a-A, x-mu
    h1,h2,h3,h4 = (math.comb(M,k)/math.comb(N,k) for k in range(1,5))
    d2 = d @ d
    fall2 = (h1-h2)*d2
    fall3 = (h1-3*h2+2*h3)*(d @ (d*d))
    fall4 = ((h1-7*h2+12*h3-6*h4)*((d*d) @ (d*d))
             + 3*(h2-2*h3+h4)*d2*d2)
    var = float(p @ (b*b))
    born2 = M*var
    born3 = M*(p @ (b*b*b))
    born4 = M*(p @ ((b*b)**2)) + 3*M*(M-1)*var**2
    v2 = (born2 + fall2)/N**2
    v3 = (born3 - fall3)/N**3
    v4 = (born4 + fall4 + 6*born2*fall2)/N**4
    f2 = t*(2*t-3*OPT)/(8*(1-z)**2)
    f3 = t*(12*t-21*OPT)/(32*(1-z)**3)
    # F'''' = T(120 T - 231 T*)/[128(1-z)^4], negative here.
    high = value(z,light)+.5*f2*v2+f3*v3/6
    low = high - OPT**2*v4/(24*(1-bmax)**4)
    assert low <= high <= value(z,light) + 1e-10
    return low, high


def bounds(a, w, light, eligible_only=True, *, check_cap=False):
    """Bounds on the expected outcome, integrating over death and all other births.

    A single intervention sets the optical trait at one of M exchangeable births.
    After it, planetary albedo is B + x/N for a forced trait x. B contains the
    N-M random survivors, plus M-1 independent weighted recruits. Its variance
    uses the finite population correction for the survivors. Death and parent
    draws are independent, and parents belong to the initial population.
    """
    assert len(a) == N and np.all((0 <= a) & (a <= 1)) and w.sum() > 1e-9
    A = float(a.mean())
    bmax = A + M / N
    assert bmax < 1 and T(A - M/N, light) < 1.5 * OPT
    # F = -(T-T*)^2. The bounds apply on the full support of the new albedo.
    # -F'' = T(3T*-2T)/(8(1-A)^2); -F''' = T(21T*-12T)/(32(1-A)^3).
    c2 = (9/64) * OPT**2 / (1 - bmax)**2
    c3 = (147/512) * OPT**2 / (1 - bmax)**3
    x = a[w > 0] if eligible_only else a
    wp = w[w > 0] if eligible_only else w
    pr = wp / wp.sum()
    weighted = float(pr @ x)
    var_parent = float(pr @ ((x - weighted)**2))
    var_survivors = M * (N - M) / (N - 1) * float(a.var()) / N**2
    var_b = var_survivors + (M - 1) * var_parent / N**2
    mean_b = ((N - M) * A + (M - 1) * weighted) / N
    # Q'(x) = E F'(B+x/N) / N. F' is decreasing and concave on the support.
    lo = (slope(mean_b + x.max()/N, light) - .5 * c3 * var_b) / N
    hi = slope(mean_b + x.min()/N, light) / N
    direction = 1 if lo > 0 else -1 if hi < 0 else 0
    best = x.max() if direction > 0 else x.min()
    top = x[wp == wp.max()]
    exact = int(np.all(top == best)) if direction else -1
    # Any reference x0 cancels in the contrast of two probability measures.
    # Each difference Q(x)-Q(x0) is (x-x0) times a slope between lo and hi.
    z = (pr - 1/len(x)) * (x - x.mean())
    g_lo = float(np.minimum(lo*z, hi*z).sum())
    g_hi = float(np.maximum(lo*z, hi*z).sum())
    # The supplement uses the coarser variance bound of 400/N^2. Verify that
    # it certifies the same optimum and direction of benefit for one draw.
    if check_cap:
        cap = M / (2*N**2)
        assert var_b <= cap
        low = (slope(mean_b + x.max()/N, light) - .5*c3*cap) / N
        assert low*hi > 0
        assert np.minimum(low*z, hi*z).sum() > 0
    # The sharper bounds are checked against the second-order envelope.
    fl, fh = expected_value(a,x,pr,light)
    ul, uh = expected_value(a,x,np.full(len(x),1/len(x)),light)
    for mu, var, low, high in ((weighted,var_parent,fl,fh),(x.mean(),x.var(),ul,uh)):
        f = value(((N-M)*A+M*mu)/N, light)
        assert f-.5*c2*(var_survivors + M*var/N**2)-1e-10 <= low <= high <= f+1e-10
    return dict(candidates=len(x), current_K=T(A,light), target_K=OPT,
                min_slope=lo, max_slope=hi, direction=direction,
                favored_min=top.min(), favored_max=top.max(),
                optimum=best if direction else '', exact=exact,
                single_min=g_lo, single_max=g_hi,
                all_min=fl-uh, all_max=fh-ul,
                gain_min=fl-value(A,light), gain_max=fh-value(A,light))


def study():
    with ARCHIVE.open() as f:
        rows = {(int(r['seed']), int(r['sign']), r['signal'], int(r['step'])): r
                for r in csv.DictReader(f) if r['signal'] in ('closed', 'held') and int(r['step']) <= 2}
    seeds = sorted({k[0] for k in rows})
    assert len(seeds) == 83 and len(rows) == 83*2*2*3
    with np.load(CODE / 'data/gray/trajectories.npz') as data:
        for seed in seeds:
            u = data[f'gradual_{seed}_population'].copy()
            prepare = np.random.default_rng([288, seed, 52088])
            for _ in range(10):
                assert sw.update(u, sw.L0, prepare, False) is not None
            reversed_a = np.empty_like(u)
            rank = np.argsort(u)
            reversed_a[rank] = u[rank[::-1]]
            for sign in (-1, 1):
                light = sw.L0 * (1 + sign * .12)
                rng = np.random.default_rng([288, seed, 52089])
                check_fingerprint(u, rows[seed, sign, 'closed', 0])
                w0 = weights(u, u, light)
                wr = weights(reversed_a, u, light)
                assert np.max(np.abs(w0-wr)) < 1e-12
                deaths = rng.choice(N, M, replace=False)
                parents = rng.choice(N, M, p=w0/w0.sum())
                rng.normal(0, sw.MUT, M)
                nxt = u.copy()
                nxt[deaths] = u[parents]
                for channel in ['closed','held']:
                    check_fingerprint(nxt, rows[seed, sign, channel, 1])
                w1 = weights(nxt, nxt, light)
                wf = weights(nxt, nxt, light, u.mean())
                for step, treatment, optical, w in [
                        (1, 'normal', u, w0), (1, 'reversed', reversed_a, wr),
                        (2, 'normal', nxt, w1), (2, 'held', nxt, wf)]:
                    for mask in (True, False):
                        yield dict(seed=seed, sign=sign, update=step, rule=treatment,
                                   pool='eligible' if mask else 'all',
                                   **bounds(optical, w, light, mask,
                                            check_cap=(mask and step == 1 and treatment == "normal")))


def save(path):
    rows = list(study())
    with path.open('w', newline='') as f:
        output = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        output.writeheader()
        output.writerows(rows)
    for pool in ['eligible','all']:
        for step, name in [(1,'normal'), (1,'reversed'), (2,'normal'), (2,'held')]:
            batch = [r for r in rows if (r['pool'], r['update'], r['rule']) == (pool,step,name)]
            assert len(batch) == 166
            def summary(k):
                lb = np.array([r[k+'_min'] for r in batch])
                ub = np.array([r[k+'_max'] for r in batch])
                return f'{(lb>0).sum()}+ {(ub<0).sum()}- [{np.median(lb):.5f},{np.median(ub):.5f}]'
            print(pool, step, name, 'exact', Counter(r['exact'] for r in batch), *(summary(k) for k in ['single','all','gain']))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    save(parser.parse_args().csv)
