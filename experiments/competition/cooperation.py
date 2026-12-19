"""Reproduce the two-region temperature test at different ages of one population."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REGIONS = HERE.parent / 'regions'
sys.path.insert(0, str(REGIONS))
import planet as p
from planet import sw

SEEDS = range(307, 507)


def expanded_trial(x, seed, sign):
    """The west always follows its own planet. Read the updated regions separately."""
    y = p.paint(x, seed, sign)
    initial = p.temperature(p.state(y))
    w0, e0 = (a.mean() for a in y)
    e = y[1].copy()
    h = p.streams(seed, 981)
    miss = p.update(y, h, sw.L0, rule='both', first=True)
    wt, et = (a.mean() for a in y)

    # Reuse the eastern losses and random numbers for each intervention.
    rng = p.streams(seed, 981)[1]
    lost = rng.choice(3000, 300, replace=False)
    draws = rng.random(300)

    def alternative(t):
        local = t + sw.Q * (e0-e)
        cum = np.cumsum(np.maximum(0, 1-sw.K*(local-sw.TOPT)**2))
        if cum[-1] < 1e-9:
            return e0, 1
        parents = np.searchsorted(cum / cum[-1], draws, side='right')
        a = e.copy()
        a[lost] = e[parents]
        return a.mean(), 0

    actual, pe = alternative(initial)
    assert actual == et and miss >= pe
    masked, pm = alternative(p.temperature(p.combined(sw.OPT, e0)))
    binary, pb = alternative(sw.TOPT + np.sign(initial-sw.TOPT) / np.sqrt(sw.K))
    u = e.copy()
    u[lost] = e[np.floor(draws*len(e)).astype(int)]
    uniform = u.mean()
    # Do not use nominally different roundoff-level albedos for the same gray flower.
    result = dict(sign=sign, T_start=initial, W_start=w0, E_start=e0,
                  W_end=wt, E_live=actual, E_masked=masked, E_binary=binary,
                  E_uniform=uniform, pause_west=miss-pe, pause_live=pe,
                  pause_masked=pm, pause_binary=pb)
    for name, a in [('live', actual), ('masked', masked), ('binary', binary),
                    ('uniform', uniform), ('held', e0)]:
        result['T_'+name] = p.temperature(p.combined(wt, a))
    return result


def trials(x, seed, age, pauses, mix=False):
    ready, prep = p.prepare(x, seed, 'shared')
    if mix:
        a = np.concatenate(ready)
        z = np.random.default_rng([288, 7641, seed]).permutation(a)
        assert np.array_equal(np.sort(z), np.sort(a))
        ready = [z[:5000], z[5000:]]
    rows = [expanded_trial(ready, seed, sign) for sign in (-1, 1)]
    assert rows[0]['E_masked'] == rows[1]['E_masked']
    assert rows[0]['E_uniform'] == rows[1]['E_uniform']
    for i, d in enumerate(rows):
        d['T_other'] = p.temperature(p.combined(d['W_end'], rows[1-i]['E_live']))
    return [dict(seed=seed, stage=age, missed_prior=pauses, missed_prep=prep,
                 E_sd=ready[1].std(), E_range=np.ptp(ready[1]), **d) for d in rows]


def run(seed):
    x = p.founded()
    rows = trials(x, seed, 'cycle00', 0)
    rng = p.streams(seed, 1)
    missed = 0
    levels = p.light(seed)
    for j, level in enumerate(levels, 1):
        missed += p.update(x, rng, level, mutate=True)
        if j % (2*sw.PERIOD) == 0:
            rows.extend(trials(x, seed, f'cycle{j//sw.PERIOD:02d}', missed))
    rng = p.streams(seed, 2)
    for _ in range(360):
        missed += p.update(x, rng, sw.L0, mutate=True)
    rows.extend(trials(x, seed, 'later', missed))
    rows.extend(trials(x, seed, 'mixed', missed, mix=True))
    x = p.founded()
    rng = p.streams(seed, 1)
    missed = sum(p.update(x, rng, sw.L0, mutate=True) for _ in levels)
    rows.extend(trials(x, seed, 'steady', missed))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with args.out.open('x', newline='') as stream, ProcessPoolExecutor(args.workers) as pool:
        for index, result in enumerate(pool.map(run, SEEDS)):
            if not index:
                writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator='\n')
                writer.writeheader()
            writer.writerows(result)
            if (index+1) % 50 == 0:
                print(index+1, 'of', len(SEEDS), flush=True)
