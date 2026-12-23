"""Separate ecological coupling on exposure from coupling on the copy."""
import argparse
from pathlib import Path
import numpy as np
from replay import run,sw,SEEDS,TARGET,simulate,starting,evaluate

def rule(kind):
    def step(a,L,rng,mutate):
        A=a.mean()
        temp=(sw.S*L*(1-A)/sw.SIG)**.25
        if kind=="shared":
            return sw.update(a,L,rng,mutate,offset=0.)
        if kind=="closed":
            return sw.update(a,L,rng,mutate)
        if kind=="gray":
            y=sw.update(a,L,rng,mutate,clamp=True)
            return temp if y is not None else None
        if kind=="separate":
            signal=(sw.S*L*(1-sw.OPT)/sw.SIG)**.25
            contrast=sw.OPT-a
        else:
            assert kind=="constant"
            signal=TARGET
            contrast=A-a
        w=np.maximum(0.,1-sw.K*(signal+sw.Q*contrast-TARGET)**2)
        total=w.sum()
        if total<1.e-9:return None
        lost=rng.choice(sw.N,sw.D,replace=False)
        parents=rng.choice(sw.N,sw.D,p=w/total)
        noise=rng.normal(0,sw.MUT,sw.D)
        a[lost]=np.clip(a[parents]+noise,0,1) if mutate else a[parents]
        return temp
    return step


def transfers(a,seed,kind):
    # Closed or altered selection at step, with independent choices for preparation.
    out={}
    for b in ("native","restored"):
        x=a.copy()
        train=rule(kind if b=="native" else "closed")
        r=np.random.default_rng([288,seed,52088])
        ready=all(train(x,sw.L0,r,False) is not None for _ in range(10))
        for way in ("native","restored"):
            label=b[0]+way[0]+"_"
            propagate=rule(kind if way=="native" else "closed")
            traces=[]
            if ready:
                for sign in (-1,1):
                    y=x.copy()
                    rng=np.random.default_rng([288,seed,52089])
                    L=sw.L0*(1.+.12*sign)
                    t=[(sw.S*L*(1.-y.mean())/sw.SIG)**.25]
                    for _ in range(2):
                        if propagate(y,L,rng,False) is None:break
                        t.append((sw.S*L*(1.-y.mean())/sw.SIG)**.25)
                    if len(t)==3:traces.append(t)
            good=len(traces)==2
            e=np.sqrt(np.mean((np.array(traces)-TARGET)**2,axis=0)) if good else (None,None,None)
            out.update({label+"measured":int(good),label+"initial":e[0],label+"two":e[2],
                        label+"rapid":int(good and e[2]<=e[0]/2)})
    return out


def one(job):
    s,amp,kind=job
    a,seq,rng=starting(s,"gradual",amplitude=amp,standard_draws=True)
    r=simulate(a,seq,rng,s,update=rule(kind))
    t=transfers(a,s,kind)
    for k in ("two","rapid","measured","initial"):
        assert r[k]==t["rr_"+k]
    return [dict(seed=s,amplitude=amp,signal=kind,**r,**t)]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--shared-only",action="store_true",help="Give all sites the actual planetary temperature with no shade offset.")
    args=p.parse_args()
    modes=("shared",) if args.shared_only else ("closed","gray","separate","constant")
    jobs=[(s,a,k) for k in modes for a in (.36,.504,.63) for s in SEEDS]
    run(one,jobs,args.destination,args.workers,40)
