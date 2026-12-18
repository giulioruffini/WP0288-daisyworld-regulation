"""Independent check of the archive and the one-update alignment signs.

Rebuild the prepared states with NumPy and the published constants. Bound the
two inverse powers of unreflected light separately. No call to alignment.py
or to the simulation package is required. Run with assertions enabled.
"""
import argparse
from collections import Counter
import itertools
from functools import lru_cache
import math
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NOTES = HERE.parent
CODE = NOTES.parent / 'src/daisyworld'
N, M, T0 = 8000, 800, 295.5
L0, S, SIGMA, K, Q = 1.26, 917., 5.67e-8, .003265, 20.


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def archived(study):
    return read(NOTES/f'{study}.csv')


def md(rows, key):
    return round(float(np.median([float(x[key]) for x in rows])), 1)


def controls():
    co = archived('controls/data/coupled')
    flat = archived('recovery/data/equal')
    for typ, n, expected in [('closed', 100, 13.8), ('gray', 100, 32.2),
                             ('separate', 100, 29.9), ('constant', 0, 27.9)]:
        batch = [r for r in co if r['signal'] == typ and float(r['amplitude']) == .63]
        assert len(batch) == 100 and sum(int(x['split']) for x in batch) == n
        assert md(batch, 'rms') == expected and md(batch, 'fixed_rms') == 27.8
        assert sum(int(x['strict']) for x in batch) == {'closed':83, 'constant':100}.get(typ,0)
    for typ in ['living', 'gray']:
        batch = [x for x in flat if x['growth']==typ and float(x['amplitude'])==.63]
        assert len(batch)==100 and not any(int(x['split']) for x in batch)
        assert all(int(x['missed'])>0 for x in batch) and md(batch,'rms')==27.8
        if typ == 'living':
            assert md(batch,'first_miss')==351
    replay = archived('controls/data/disconnect')
    for rule, block, val in [('closed','1',13.3),('gray','1',31.9),('gray','2',15.2)]:
        batch = [x for x in replay if (x['mutate'], x['signal'], x['block'])==('1',rule,block)]
        assert len(batch)==83 and md(batch,'rms')==val and md(batch,'gray')==27.8
        if rule=='gray' and block=='1':
            assert all(int(x['split_steps'])==540 and int(x['missed'])>0 for x in batch)
            assert md(batch,'missed')==254 and all(float(x['rms'])>float(x['gray']) for x in batch)
        else:
            assert all(float(x['rms'])<float(x['gray']) for x in batch)
    smooth = archived('temperature/data/histories')
    for signal, val in [('thermal', 11.5), ('separate', 28.4)]:
        batch = [x for x in smooth if x['series']=='sine' and x['signal']==signal]
        assert len(batch)==100 and all(int(x['strict']) and x['patch']=='gray' for x in batch)
        assert md(batch,'rms')==val and md(batch,'fixed_rms')==15.2
    table = archived('local_cooling/data/steps')
    for rule, val in [('original',1.3), ('reversed',20.3)]:
        batch = [x for x in table if x['pairing']==rule]
        assert len(batch)==83 and md(batch,'initial')==9.1 and md(batch,'after_two')==val
    steps = archived('controls/data/consequence')
    for rule, val in [('closed',1.9), ('held',43.8), ('return',1.9)]:
        batch = [x for x in steps if x['signal']==rule and x['step']=='10']
        assert len(batch)==166
        errors = np.array([float(x['T'])-T0 for x in sorted(batch,key=lambda x:(int(x['seed']),x['sign']))])
        assert round(float(np.median(np.mean(errors.reshape(-1,2)**2,axis=1)**.5)),1)==val
    print('Archived controls, step responses and continued cycles agree.')
    return {(int(x['seed']),int(x['sign']),x['signal'],int(x['step'])):x for x in steps}


def new_weights(x, L, forced=None):
    a = float(x.mean())
    t = (S*L*(1-(a if forced is None else forced))/SIGMA)**.25
    return (1-K*(t+Q*(a-x)-T0)**2).clip(min=0)


def next_population(x, w, random):
    idx = random.choice(N, M, replace=False)
    who = np.searchsorted(np.cumsum(w)/w.sum(), random.random(M), side='right')
    random.standard_normal(M)
    z = x.copy()
    z[idx] = x[who]
    return z


def independent_batch(a, x, weights, L):
    """Expand each power of unreflected light and bound its tail.

    Construct the moments by equality partitions of the indices in the sum.
    Birth positions are iid. For deaths, repeated indices in the sum over
    the population share an indicator; k distinct indices carry weight
    (M)_k/(N)_k. No derivative expression from alignment.py is used.
    """
    mu = np.average(x,weights=weights)
    z = ((N-M)*a.mean()+M*mu)/N
    scale = N*(1-z)
    # The moments are for (A_next-z)/(1-z).
    d, b = (a.mean()-a)/scale, (x-mu)/scale
    pop = [0.,0.,d @ d,(d*d) @ d,(d*d) @ (d*d)]
    born = [0.,0.] + [np.average(v,weights=weights) for v in (b*b,b*b*b,(b*b)**2)]
    @lru_cache(None)
    def distinct(exponents):
        if not exponents:
            return 1.
        e, tail = exponents[0], exponents[1:]
        return pop[e]*distinct(tail)-sum(distinct(tail[:j]+(v+e,)+tail[j+1:])
                                         for j,v in enumerate(tail))
    births, deaths = [1.], [1.]
    for k in range(1,5):
        dsum, bsum=0.,0.
        for part,count in partitions(k).items():
            m = len(part)
            falling = math.perm(M,m)
            dsum += count*falling/math.perm(N,m)*distinct(part)
            bsum += count*falling*math.prod(born[i] for i in part)
        deaths.append(dsum)
        births.append(bsum)
    moments=[sum(math.comb(k,j)*births[j]*deaths[k-j] for j in range(k+1)) for k in range(5)]
    rho=(M/N+abs(z-a.mean()))/(1-z)
    assert 0<rho<1 and moments[4]>=0
    def series(power):
        coeff=[1.]
        for k in range(1,6):
            coeff.append(coeff[-1]*(k-1-power)/k)
        return np.dot(coeff[:5], moments), abs(coeff[5])*moments[4]*rho/(1-rho)
    s, ds=series(.25)
    t, dt=series(.5)
    temp=(L*S*(1-z)/SIGMA)**.25
    return -T0**2+2*T0*temp*s-temp**2*t, 2*T0*temp*ds+temp**2*dt


@lru_cache(None)
def partitions(k):
    counts=Counter()
    for seq in itertools.product(range(k),repeat=k):
        if all(j<=1+max(seq[:n],default=-1) for n,j in enumerate(seq)):
            counts[tuple(sorted(Counter(seq).values()))]+=1
    return counts


def independent(a, w, L, eligible, row):
    """Use only the support [0,1] to bound fluctuations of the next mean.

    The variance of B is at most 2M/(4N^2) even before knowing its two
    empirical variances. Jensen and the maximum second derivative bound
    each expectation of (1-Z)^(-p). The resulting slope bounds are then
    used in a centered comparison, with no Taylor approximation to Q.
    """
    mask = w>0 if eligible else np.ones(N, dtype=bool)
    x, weights = a[mask],w[mask]
    probs = weights/weights.sum()
    mu = np.average(x,weights=weights)
    c = (S*L/SIGMA)**.25
    A = float(a.mean())
    upper = A + M/N
    mu0 = (1-M/N)*A+(M-1)*mu/N
    def inv(p):
        curvature = p*(p+1)*(1-upper)**(-p-2)
        return (1-mu0)**(-p), (1-mu0-1/N)**(-p) + curvature*M/(4*N*N)
    l,u=inv(.5)
    v,h=inv(.75)
    # F'=c^2 (1-Z)^(-1/2)/2 - c*T0 (1-Z)^(-3/4)/2
    low = (c*c*l-c*T0*h)/(2*N)
    high = (c*c*u-c*T0*v)/(2*N)
    assert low*high>0
    d = 1 if low>0 else -1
    assert int(row['direction'])==d
    optimum = x.max() if d>0 else x.min()
    self_best = np.flatnonzero(weights == weights.max())
    good = int(np.all(x[self_best]==optimum))
    assert good==int(row['exact'])
    center, radius=(low+high)/2, (high-low)/2
    advantage = center*(mu-x.mean())
    uncertainty = radius*np.abs((x-mu)*(probs-1/len(x))).sum()
    assert abs(advantage)>uncertainty
    assert (advantage>0)==(float(row['single_min'])>0)
    assert (advantage<0)==(float(row['single_max'])<0)
    assert low <= float(row['max_slope']) and high >= float(row['min_slope'])
    assert advantage + uncertainty >= float(row['single_min'])
    assert advantage - uncertainty <= float(row['single_max'])
    if eligible:
        a1,e1=independent_batch(a,x,weights,L)
        a0,e0=independent_batch(a,x,np.ones(len(x)),L)
        diff=a1-a0
        err=e1+e0+1.e-8
        assert abs(diff)>err
        assert diff-err <= float(row['all_max']) and diff+err >=float(row['all_min'])
        assert (diff>0)==(float(row['all_min'])>0)
        assert (diff<0)==(float(row['all_max'])<0)
        # The 799 unaltered parents and random deaths determine the
        # background. The imposed trait can be any eligible adult shade.
        assert abs(float(row['optimum'])-optimum)<1.e-12
        assert int(row['candidates'])==len(x)
    return good, int(advantage>0)


def verify(path):
    control=controls()
    all_rows = read(path)
    rows = {(int(r['seed']),int(r['sign']),int(r['update']),r['rule'],r['pool']):r for r in all_rows}
    assert len(rows)==len(all_rows)==83*2*4*2
    seeds = sorted(int(r['seed']) for r in read(CODE/'data/gray/status.csv')
                   if r['history']=='gradual' and r['established']=='1')
    stats = Counter()
    with np.load(CODE/'data/gray/trajectories.npz') as data:
        for seed in seeds:
            u=data[f'gradual_{seed}_population']
            rng=np.random.default_rng([288,seed,52088])
            for _ in range(10):
                u=next_population(u, new_weights(u,L0),rng)
            reversed_a=np.sort(u)[::-1][np.argsort(np.argsort(u))]
            for sign in (-1,1):
                level=L0*(1+.12*sign)
                w=new_weights(u,level)
                z=next_population(u,w,np.random.default_rng([288,seed,52089]))
                for i, x in enumerate([u,z]):
                    for channel in ['held','closed']:
                        assert sha256(x.astype('<f8').tobytes()).hexdigest()==control[seed,sign,channel,i]['fingerprint']
                for i, rule, shade, weight in [(1,'normal',u,w), (1,'reversed',reversed_a,w),
                                              (2,'normal',z,new_weights(z,level)),
                                              (2,'held',z,new_weights(z,level,u.mean()))]:
                    for pool in ('eligible','all'):
                        key=seed,sign,i,rule,pool
                        exact, gain=independent(shade,weight,level,pool=='eligible',rows[key])
                        stats[pool,i,rule,sign,'exact']+=exact
                        stats[pool,i,rule,sign,'gain']+=gain
    for pool in ('eligible','all'):
        for (i,rule), per_sign in {
            (1,'normal'): ((0,83),(5,83)), (1,'reversed'): ((0,0),(0,0)),
            (2,'normal'): ((0,83),(0,0)), (2,'held'): ((0,0),(0,0))}.items():
            for sign, pair in zip((-1,1),per_sign):
                assert tuple(stats[pool,i,rule,sign,k] for k in ('exact','gain'))==pair
    # Full-batch comparisons are relative to uniform, not the current error.
    # Check the numbers of single- and all-vacancy tests and the worked example.
    sample=rows[7,-1,1,'normal','eligible']
    assert round(float(sample['current_K']),2)==284.75
    assert round(float(sample['favored_min']),3)==.096
    assert float(sample['optimum'])==0.
    assert min(min(abs(float(r[k])) for k in ('single_min','single_max')) for r in all_rows)>1.e-3
    assert min(min(abs(float(r[k])) for k in ('all_min','all_max')) for r in all_rows)>9.e-3
    batch_counts = Counter((int(r['update']),r['rule'],int(r['sign'])) for r in all_rows
                           if r['pool']=='eligible' and float(r['all_min'])>0)
    assert batch_counts == {(1,'normal',-1):83,(1,'normal',1):83,(2,'normal',-1):83,(2,'normal',1):44}
    print('Second calculation agrees on every maximizing shade and marginal gain sign.')
    print('Independent series bounds agree on every full-update gain for the eligible pool.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='?',default=HERE/'data/alignment.csv')
    verify(parser.parse_args().csv)
