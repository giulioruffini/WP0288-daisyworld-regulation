"""Longer exposures in the independent survey and finite-size controls in WP0288."""
import argparse
from pathlib import Path
import numpy as np
from replay import sw,simulate,starting,run,SEEDS,TARGET
import phase

PERIODS=(35,115,300,375,500,1000)


def replacement(a,light,rng,mutate,mix=None):
    """Variable-size form of switch.update. The mixture uses an independent mask."""
    n=len(a)
    A=a.mean()
    T=(sw.S*light*(1-A)/sw.SIG)**.25
    local=T+sw.Q*(A-a)
    w=np.maximum(0.,1-sw.K*(local-TARGET)**2)
    if w.sum()<1.e-9:return None
    d=n//10
    dead=rng.choice(n,d,replace=False)
    parents=rng.choice(n,d,p=w/w.sum())
    z=rng.normal(0,sw.MUT,d)
    if mix is not None:
        z*=np.where(mix.random(d)<.01,5.,np.sqrt(.75/.99))
    a[dead]=np.clip(a[parents]+z,0,1) if mutate else a[parents]
    return T


def probe(a,seed):
    state=sw.snapshot(a,0)
    out=dict(mean=state["mean"],sd=state["sd"],split=state["split"],gray=state["returned"],
             measured=0,rapid=0,initial=None,one=None,two=None)
    b=a.copy()
    draws=np.random.default_rng([288,seed,52088])
    for _ in range(10):
        if replacement(b,sw.L0,draws,False) is None:return out
    errors=[]
    for sign in (-1,1):
        x=b.copy()
        rnd=np.random.default_rng([288,seed,52089])
        level=sw.L0*(1.+.12*sign)
        track=[]
        for i in range(3):
            track.append((sw.S*level*(1.-x.mean())/sw.SIG)**.25-TARGET)
            if i<2 and replacement(x,level,rnd,False) is None:return out
        errors.append(track)
    e0,e1,e2=np.sqrt(np.mean(np.square(errors),axis=0))
    return dict(out,initial=e0,one=e1,two=e2,measured=1,rapid=int(e2<=.5*e0))


def population(job):
    n,seed=job
    out=[]
    for history in ("gradual","late"):
        for mixture in (0,1):
            a,levels,rng=starting(seed,history,n=n)
            mix=np.random.default_rng([288,7311,n,seed]) if mixture else None
            def step(x,L,random,mutate):
                return replacement(x,L,random,mutate,mix)
            r=simulate(a,levels,rng,seed,update=step,evaluate_copy=probe)
            out.append(dict(n=n,seed=seed,history=history,mixture=mixture,**r))
    return out


def longer(job):
    p,seed=job
    start=8000
    end=((start+p-1)//p+20)*p
    amplitude=.625
    t=np.arange(end)
    levels=sw.L0+amplitude*np.minimum(1.,t/3600)*np.sin(2*np.pi*t/p)
    rng=np.random.default_rng(seed)
    a=np.clip(rng.normal(sw.OPT,.02,6000),0,1)
    scores={i:[] for i in (start,end)}
    rec=dict(period=p,seed=seed,updates=end)
    errors=[]
    albedo=[]
    for g,level in enumerate(levels):
        v=replacement(a,level,rng,True)
        if v is None:
            return [dict(rec,stopped=g)]
        if start-4*p<g<start:
            scores[start].append(sw.distribution(a)[0])
        if g==start-1:
            val=np.mean(scores[start])
            rec.update(original_score=val,original_split=int(val>.35))
        if g>end-4*p:
            scores[end].append(sw.distribution(a)[0])
        if g>=end-4*p:
            errors.append(v-TARGET)
            albedo.append(a.mean())
    assert len(scores[start])==len(scores[end])==4*p-1
    val=np.mean(scores[end])
    return [dict(rec,stopped=end,extended_score=val,extended_split=int(val>.35),
                 fraction=np.mean(np.array(scores[end])>.35),swing=np.ptp(albedo),
                 rms=np.mean(np.square(errors))**.5,**probe(a,seed))]


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("size","long"))
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    if args.study=="size":
        jobs=[(n,s) for s in SEEDS for n in (2000,8000,32000)]
        run(population,jobs,args.destination,args.workers,30)
    else:
        jobs=[(p,s) for s in range(40) for p in PERIODS]
        run(longer,jobs,args.destination,args.workers,24)
