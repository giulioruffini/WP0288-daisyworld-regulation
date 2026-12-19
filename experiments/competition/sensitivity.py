"""Recenter the west, leaving the prepared eastern population untouched.

Compute the response of the eastern mean to a small change in western albedo.
The finite changes of the paired western test do not enter this calculation.
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from scipy.special import ndtr
import pandas as pd
from cooperation import SEEDS, p, sw


def expected_children(a, sigma):
    if not sigma:
        return a
    lo, hi = -a/sigma, (1-a)/sigma
    left, right = np.exp(-lo**2/2), np.exp(-hi**2/2)
    return a*(ndtr(hi)-ndtr(lo)) + sigma*(left-right)/np.sqrt(2*np.pi) + ndtr(-hi)


def measure(seed, stage, x):
    # Choose only the western mean so the physical climate is exactly at target.
    east=p.prepare(x,seed,'shared')[0][1]
    ae=east.mean()
    aw=(8*sw.OPT-3*ae)/5
    def err(z):
        return p.temperature(p.combined(z,ae))-sw.TOPT
    h=1e-6
    assert h<aw<1-h and abs(err(aw))<2e-12
    d=east-ae
    assert (abs(sw.Q*d)+max(abs(err(aw-h)),abs(err(aw+h)))<sw.K**(-.5)).all()
    result=dict(seed=seed,stage=stage,E_start=ae,E_sd=east.std(),recentered_W=aw)
    for name,sigma in [('copy',0.),('mutate',sw.MUT)]:
        m=expected_children(east,sigma)
        def growth(z):
            weights=np.maximum(0.,1-sw.K*(err(z)-sw.Q*d)**2)
            return p.R*(np.average(m,weights=weights)-ae)
        direct=(growth(aw+h)-growth(aw-h))/(2*h)
        cov=np.mean(d*(m-m.mean()))
        c=sw.TOPT/(4*(1-sw.OPT))
        slope=-5/8*c*2*p.R*sw.K*sw.Q*cov/(1-sw.K*sw.Q**2*east.var())
        assert abs(slope-direct)<2e-8
        result[name]=slope
        result[name+'_direct']=direct
    return result


def repeat(seed):
    x=p.founded()
    rows=[measure(seed,'cycle00',x)]
    rng=p.streams(seed,1)
    for j,level in enumerate(p.light(seed),1):
        p.update(x,rng,level,mutate=True)
        if j in (300,780,1380):
            rows.append(measure(seed,'cycle%02d'%(j//30),x))
    x=p.founded()
    rng=p.streams(seed,1)
    for _ in range(1380):
        p.update(x,rng,sw.L0,mutate=True)
    return rows+[measure(seed,'steady',x)]


if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        frame=pd.DataFrame([row for rows in pool.map(repeat,SEEDS) for row in rows])
    old=pd.read_csv(sys.argv[1],float_precision='round_trip').query('sign<0')
    j=frame.merge(old,on=['seed','stage'],validate='one_to_one',suffixes=['','_old'])
    assert len(j)==1000
    for name in ['E_start','E_sd']:
        np.testing.assert_array_equal(j[name],j[name+'_old'])
    m=frame.groupby('stage')[['copy','mutate']].median()
    print(m.to_string())
    print('Ratio of cycle and steady medians',m.loc['cycle46']/m.loc['steady'])
    for k in ['copy','mutate']:
        print('Largest absolute discrepancy',k,(j[k]-j[k+'_direct']).abs().max())
        assert (frame.query("stage=='cycle46'")[k].to_numpy() <
                frame.query("stage=='steady'")[k].to_numpy()).all()
    frame.to_csv(sys.argv[2],index=False,mode='x',float_format='%.12g')
