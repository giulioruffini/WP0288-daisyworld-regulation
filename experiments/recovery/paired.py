"""Paired counts for the comparison at equal age, with and without matching."""
import numpy as np


def compare(rows, field, seed):
    """Resample entire pairs. A difference of one equals one percentage point here."""
    pairs = rows.pivot(index="seed", columns="history", values=field)
    assert len(pairs) == 100 and not pairs.isna().any().any()
    x, y = (pairs[k].to_numpy(dtype=int) for k in ("cycles", "control"))
    assert np.isin([x, y], [0, 1]).all()
    diff = x - y
    rng = np.random.default_rng([288, 120, seed])
    estimates = rng.choice(diff, (10000, 100)).sum(axis=1)
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return tuple(int(k) for k in (x.sum(), y.sum(), (diff > 0).sum(),
                                  (diff < 0).sum(), diff.sum())) + (float(lo), float(hi))
