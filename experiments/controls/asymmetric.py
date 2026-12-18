"""Vary the bright and dim excursions separately, then match the cycle mean."""
import argparse
from pathlib import Path
import numpy as np
from bounds import treatment,edges
from replay import SEEDS, sw, LAST, STEPS, run, simulate, starting

def cycle(u,bright,dim,law):
    """Fractional deviation from L0. Both variants start at a rising mean crossing."""
    if law=="halves":
        x=np.sin(u)
        return np.where(x>0,bright*x,dim*x)
    assert law=="harmonic"
    a=(bright+dim)*.5
    b=(dim-bright)*.5
    assert a>4*abs(b)
    phase=np.arcsin(-2*b/(a+np.sqrt(a*a+8*b*b)))
    p=u+phase
    return a*np.sin(p)+b*np.cos(2*p)

def settings(s,bright,dim,law):
    if bright==dim:
        return starting(s,"gradual",amplitude=sw.L0*bright)
    rng=np.random.default_rng(s)
    rng.normal(sw.OPT,.02,sw.N)
    err=sw.weather(rng.normal(0,1,STEPS),None)
    t=np.arange(STEPS)
    signal=cycle(2*np.pi*t/sw.PERIOD,bright,dim,law)
    levels=sw.L0*(1.+signal*np.clip(t/840,0,1))*(1.+err)
    return np.full(sw.N,sw.OPT),levels,rng

def one(job):
    s,bright,dim,law=job
    out=[]
    for hi in (1.,.90):
        a,levels,rng=settings(s,bright,dim,law)
        hist=[]
        r=simulate(a,levels,rng,s,period=sw.PERIOD,update=treatment("clip",0.,hi,hist))
        t=(sw.S*levels*(1-np.asarray(hist))/sw.SIG)**.25
        cause="none"
        if not r["strict"]:
            j=r["first_miss"]
            cause="hot" if t[j]>sw.TOPT else "cold"
        out.append(dict(seed=s,bright=bright,dim=dim,law=law,hi=hi,
             mean_light=levels[-LAST:].mean(),first_failure=cause,
             **r,**edges(a,0.,hi)))
    return out

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    pairs=[(b,b,"halves") for b in (.40,.45,.50)]
    pairs+=[(b,d,rule) for b,d in [(.4,.5),(.5,.4)] for rule in ("halves","harmonic")]
    for b,d,k in pairs:
        x=cycle(np.linspace(0,2*np.pi,600000,endpoint=False),b,d,k)
        np.testing.assert_allclose([x[0],x.max(),x.min(),x.mean()],
                [0.,b,-d,0. if k=="harmonic" else (b-d)/np.pi],atol=5.e-10)
    run(one,[(s,b,d,k) for s in SEEDS for b,d,k in pairs],args.destination,args.workers,35)
