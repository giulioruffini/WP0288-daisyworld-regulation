"""Keep the shared climate and local recruitment, vary the thermal reference.

Start with uninterrupted exposure histories from two pre-existing batches.
Vary only continuation at steady light. Always restore the usual regional
reference for the one-lifetime preparation and the two-update test.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REG = HERE.parent / "regions"
sys.path.insert(0, str(REG))
import planet as p
from planet import sw
from run import light_trial

DATES = (0, 40, 80, 120, 180, 240, 360)
RULES = ('mutation', 'copies', 'pair')


class CopyDraws:
    """Suppress mutation without changing the later vacancy and parent draws."""
    def __init__(self, rng):
        self.rng = rng
        self.choice, self.random = rng.choice, rng.random

    def normal(self, *args):
        return np.zeros_like(self.rng.normal(*args))


def probe(x, seed, shuffle=False):
    y, prep = p.prepare(x, seed, "shared")
    test = light_trial(y, seed, "shared")
    all_sites = np.concatenate(y)
    A = all_sites.mean()
    V = all_sites.var()
    gap = y[0].mean()-y[1].mean()
    within = sum(len(a)*a.var() for a in y)/sw.N
    assert abs(V-within-(15./64.)*gap**2) < 1.e-13
    extra = {}
    if shuffle:
        moved = np.random.default_rng([288,7641,seed]).permutation(all_sites)
        mixed = np.split(moved, [p.SIZES[0]])
        after = light_trial(mixed, seed, "shared")
        assert abs(after["initial"]-test["initial"])<1.e-11
        assert after["light_wait"] == 0
        extra = dict(mixed_two=after['two'], mixed_rapid=after['rapid'])
    return dict(prep=prep, temperature=p.temperature(A), gap=gap, variance=V,
                within=within, share=within/V if V else 0., **test, **extra)


def run(job):
    batch, seed = job
    start, pauses, _ = p.expose(seed, "shared")
    assert not pauses
    arr = np.concatenate(start)
    d, l = arr[arr < .5].mean(), arr[arr >= .5].mean()
    rows = []
    for rule in RULES:
        for reference in ('regional', 'planetary'):
            x = [a.copy() for a in start]
            g = p.streams(seed, 2)
            if rule == 'pair':
                x = [np.where(a < .5, d, l) for a in x]
                assert abs(p.state(x)-p.state(start)) < 1e-14
            if rule != 'mutation':
                g = [CopyDraws(h) for h in g]
            climate = 'shared' if reference=='regional' else 'global'
            waits = 0
            for t in range(361):
                if t in DATES:
                    info = probe(x, seed, shuffle=t==360)
                    rows.append(dict(batch=batch, seed=seed, rule=rule, reference=reference,
                                     time=t, waits=waits, dark=d, light=l, **info))
                if t < 360:
                    waits += p.update(x, g, sw.L0, climate=climate, mutate=True)
            if rule == 'pair':
                assert set(np.concatenate(x)).issubset({d,l})
    return rows


def jobs():
    s = pd.read_csv(REG/'data/episodes.csv')
    s = s.query("date=='cycles' and climate=='shared' and exposure_wait==0")
    s = s[s.batch.isin(['first','repeat'])]
    assert s.groupby('batch').size().to_dict()=={'first':70, 'repeat':62}
    return list(s[['batch','seed']].itertuples(index=False, name=None))


def verify(data):
    assert len(data)==len(DATES)*6*132
    assert not data.duplicated(['seed','rule','reference','time']).any()
    assert not data[['temperature','gap','within','share','initial','two']].isna().any().any()
    baseline = data.query("time==0")
    assert baseline.groupby(['seed','rule']).two.nunique().max()==1
    assert (data.rapid==(2*data.two<=data.initial)).all()
    archived = pd.read_csv(REG/'organization.csv')
    for day, stage in [(0,'cycles'),(360,'steady')]:
        obs = data.query("batch=='first' and rule=='mutation' and reference=='regional' and time==@day")
        ref = archived[archived.stage==stage].sort_values('seed')
        obs = obs.sort_values('seed')
        for k in ('seed','variance','within','initial','one','two','rapid'):
            np.testing.assert_allclose(obs[k], ref[k], rtol=0., atol=1e-12)
        if day==360:
            mix = archived[archived.stage=='mixed'].sort_values('seed')
            np.testing.assert_allclose(obs.mixed_two, mix.two, rtol=0., atol=1e-12)
    finale = data.query('time==360')
    print(finale.groupby(['batch','rule','reference']).agg(
        n=('seed','size'), half=('rapid','sum'), two=('two','median'),
        share=('share','median'), variance=('variance','median'), T=('temperature','median'),
        pause=('waits','sum'), prep=('prep','sum'), trial=('light_wait','sum')))
    pair = finale.query("rule=='pair' and reference=='regional'")
    unresponsive = pair[pair.rapid == 0]
    assert len(pair) == 132 and len(unresponsive) == 72
    assert (unresponsive.within < 1e-25).all()
    np.testing.assert_allclose(unresponsive.gap, unresponsive.light-unresponsive.dark,
                               rtol=0., atol=1e-13)
    assert pair.mixed_rapid.sum() == 132
    assert baseline.query("rule=='pair' and reference=='regional'").rapid.sum() == 132
    assert finale.query("rule=='pair' and reference=='planetary'").rapid.sum() == 132
    paired = finale.pivot(index=['batch','rule','seed'], columns='reference',values=['share','two'])
    print('Pairs with a larger within-region share and less temperature error at planetary reference')
    print(((paired.share.planetary>paired.share.regional) &
           (paired.two.planetary<paired.two.regional)).groupby(level=[0,1]).sum())
    print('Rapid after permutation')
    print(finale.groupby(['batch','rule','reference']).mixed_rapid.sum())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument('--output', type=Path, help='Run the simulations and write a new CSV.')
    opt.add_argument('--workers', type=int, default=3)
    args = opt.parse_args()
    pd.set_option('display.width', 175)
    pd.set_option('display.max_columns', None)
    if args.output:
        with ProcessPoolExecutor(args.workers) as pool:
            result = pd.DataFrame([x for items in pool.map(run, jobs()) for x in items])
        verify(result)
        result.to_csv(args.output, index=False, mode='x')
    else:
        verify(pd.read_csv(HERE/'data/regions.csv'))
