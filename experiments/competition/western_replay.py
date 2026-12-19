"""Reconstruct the archived sample with a second implementation.

Same exogenous random streams, independent implementation of climate, lotteries
and probes. The final probes also vary the strength assigned to the binary cue.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T, k, q, m = 295.5, .003265, 20., .008
l0, sig, flux = 1.26, 5.67e-8, 917.
gray = 1 - T**4*sig/(flux*l0)
d = k**-.5


def pair(seed, stage):
    return [np.random.default_rng((288, 34077, seed, stage, ix)) for ix in range(2)]


def thermal(reflectivity, l=l0):
    return (flux*l*(1-reflectivity)/sig)**.25


def light(seed):
    g = np.random.default_rng(seed)
    g.normal(size=8000)
    z = g.normal(size=1380)
    y = np.zeros(1380)
    for i in range(1,len(z)):
        y[i] = y[i-1] - y[i-1]/15. + .03*np.sqrt(2./15.)*z[i]
    n = np.arange(len(y))
    return (1+y)*(l0+.63*np.minimum(1,n/840)*np.sin(2*np.pi*n/30))


def lottery(a, t, u):
    local = t + q*(np.mean(a)-a)
    scores = np.maximum(1.-k*(local-T)**2,0.)
    c = np.cumsum(scores)
    if c[-1] < 1e-9:
        return None
    # Draw against the unnormalized cumulative total.
    return a[np.searchsorted(c,u*c[-1],side='right')]


def grow(x,levels,g,mutate):
    lost = 0
    for level in levels:
        temp = thermal((5*x[0].mean()+3*x[1].mean())/8,level)
        for a,s in zip(x,g):
            n = len(a)//10
            at = s.choice(len(a),n,False)
            y = lottery(a,temp,s.random(n))
            eps = s.normal(0.,m,n) if mutate else 0
            if y is None:
                lost += 1
            else:
                a[at] = np.clip(y+eps,0.,1.)
    return lost


def trial(seed, x, key, waits, shuffle=False):
    a,b = [v.copy() for v in x]
    prep = grow([a,b],[l0]*10,pair(seed,8),False)
    if shuffle:
        all_sites = np.random.default_rng([288,7641,seed]).permutation(np.r_[a,b])
        a,b = all_sites[:5000],all_sites[5000:]
    w = np.random.default_rng([288,87781,seed]).permutation(a)
    west,east = pair(seed,981)
    deadw = np.r_[west.choice(2000,200,False),2000+west.choice(3000,300,False)]
    deade = east.choice(3000,300,False)
    uw,ue = west.random(500),east.random(300)
    rest = np.delete(b,deade).sum()
    def change(t):
        values = lottery(b,t,ue)
        return (b.mean(),1) if values is None else ((rest+values.sum())/3000,0)
    out = []
    for sign in (-1,1):
        w[:2000] = gray+sign*.345
        start = thermal((w.sum()+b.sum())/8000)
        newborn = lottery(w,start,uw)
        final = w.sum() if newborn is None else np.delete(w,deadw).sum()+newborn.sum()
        x0,p0 = change(start)
        x1,p1 = change(thermal((5000*gray+b.sum())/8000))
        x2,p2 = change(T+np.sign(start-T)*d)
        x3 = (rest+b[(3000*ue).astype(int)].sum())/3000
        row=dict(seed=seed,stage=key,sign=sign,missed_prior=waits,missed_prep=prep,
                 T_start=start,W_start=w.mean(),W_end=final/5000,E_start=b.mean(),
                 E_sd=b.std(),E_range=np.ptp(b),pause_west=int(newborn is None),
                 pause_live=p0,pause_masked=p1,pause_binary=p2)
        for label,v in [('live',x0),('masked',x1),('binary',x2),('uniform',x3),('held',b.mean())]:
            if label!='held':
                row['E_'+label] = v
            row['T_'+label] = thermal((final+v*3000)/8000)
        if key=='cycle46':
            for label,amplitude in [('one',1.),('half',d/2),('full',d)]:
                me,pe = change(T+np.sign(start-T)*amplitude)
                row[label+'_T'] = thermal((final+me*3000)/8000)
                row[label+'_E'] = me
                row[label+'_pause'] = pe
        out.append(row)
    for i in [0,1]:
        out[i]['T_other'] = thermal((out[i]['W_end']*5+out[1-i]['E_live']*3)/8)
    return out


def reconstruct(seed):
    def begin():
        return [np.full(n,gray) for n in (5000,3000)]
    x = begin()
    rng = pair(seed,1)
    missed = 0
    result = trial(seed,x,'cycle00',0)
    groups=light(seed).reshape(-1,60)
    for j,part in enumerate(groups,1):
        missed += grow(x,part,rng,True)
        result += trial(seed,x,f'cycle{2*j:02d}',missed)
    missed += grow(x,[l0]*360,pair(seed,2),True)
    result += trial(seed,x,'later',missed)
    result += trial(seed,x,'mixed',missed,True)
    x = begin()
    missed = grow(x,[l0]*1380,pair(seed,1),True)
    return result+trial(seed,x,'steady',missed)


if __name__=='__main__':
    old = pd.read_csv(sys.argv[1] if len(sys.argv)>1 else HERE/'data'/'trials.csv.gz',
                      float_precision='round_trip')
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv)>3 else 4) as pool:
        frame=pd.DataFrame([row for rows in pool.map(reconstruct,range(307,507)) for row in rows])
    assert len(frame)==len(old)==10800
    cols=['stage','seed','sign']
    frame=frame.set_index(cols).sort_index()
    old=old.set_index(cols).sort_index()
    assert frame.index.equals(old.index)
    diff=(frame[old.columns]-old).abs()
    print('Maximum absolute discrepancy',diff.max().max(),flush=True)
    for key in old:
        np.testing.assert_allclose(frame[key],old[key],atol=2e-11,rtol=0,err_msg=key)
    for key in [k for k in old if k.startswith('T_')]:
        assert ((abs(frame[key]-T)<=d/2)==(abs(old[key]-T)<=d/2)).all()
    z=frame.loc['cycle46']
    for label in ('one','half','full'):
        ok=(abs(z[label+'_T']-T)<=d/2).unstack()
        signed=((z[label+'_E']-z.E_start)*z.index.get_level_values('sign')<0)
        gap=z[label+'_E'].unstack()
        print(label,'both in band, response in right direction, median newborn contrast, pauses',
              ok.all(axis=1).sum(),signed.sum(),(10*(gap[-1]-gap[1])).median(),z[label+'_pause'].sum())
    if len(sys.argv)>2:
        z[[c for c in z.columns if c not in old]].to_csv(sys.argv[2],mode='x',float_format='%.12g')
