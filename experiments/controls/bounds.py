"""Separate a hard bound on individual shades from a hard cap on displayed density."""
from pathlib import Path
import argparse
import numpy as np
from replay import SEEDS, sw, LAST, STEPS, run, simulate, starting, digest, evaluate

AMPLITUDES=(.252,.315,.36,.441,.504,.567,.63)
RANGES=((0.,.95),(0.,.90),(0.,.85),(0.,.80),(.10,.90))


def boundary(x,mode,lo,hi):
    if mode=="clip":
        return np.clip(x,lo,hi)
    assert mode=="reflect"
    # Mirror only out-of-bounds proposals, preserving all other values bit for bit.
    bad=(x<lo)|(x>hi)
    if bad.any():
        w=hi-lo
        y=(x[bad]-lo)%(2*w)
        x[bad]=lo+np.minimum(y,2*w-y)
    return x


def treatment(mode,lo,hi,obs=None):
    """Match switch.update except for where out-of-range offspring are placed."""
    def update(a,level,rng,mutate):
        albedo=a.mean()
        temp=(sw.S*level*(1.-albedo)/sw.SIG)**.25
        local=temp+sw.Q*(albedo-a)
        w=np.maximum(0.,1-sw.K*(local-sw.TOPT)**2)
        total=w.sum()
        if obs is not None:
            obs.append(albedo)
        if total<1.e-9:
            return None
        deaths=rng.choice(sw.N,sw.D,replace=False)
        parents=rng.choice(sw.N,sw.D,p=w/total)
        noise=rng.normal(0,sw.MUT,sw.D)
        a[deaths]=boundary(a[parents]+noise,mode,lo,hi) if mutate else a[parents]
        return temp
    return update


def edges(a,lo,hi):
    high=a[a>=.5]
    low=a[a<.5]
    assert len(a)==sw.N and a.min()>=lo and a.max()<=hi
    return dict(high_count=len(high),high_shade=high.mean() if len(high) else None,
                low_shade=low.mean() if len(low) else None,at_high=int((a==hi).sum()),
                top_bin=int((a>=hi-.01).sum()),at_low=int((a==lo).sum()),
                bottom_bin=int((a<lo+.01).sum()),more95=int((a>=.95).sum()))


def one(job):
    seed,amp,lo,hi=job
    out=[]
    for mode in ("clip","reflect"):
        a,levels,rng=starting(seed,"gradual",amplitude=amp)
        obs=[]
        rule=treatment(mode,lo,hi,obs)
        r=simulate(a,levels,rng,seed,period=sw.PERIOD,update=rule)
        assert len(obs)==STEPS
        out.append(dict(seed=seed,amplitude=amp,lo=lo,hi=hi,mode=mode,
                        Amin=min(obs[-LAST:]),Amax=max(obs[-LAST:]),
                        **r,**edges(a,lo,hi)))
    return out


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--moderate",action="store_true",help="Repeat narrower ranges at smaller forcing amplitudes.")
    args=p.parse_args()
    jobs=[(s,a,0.,1.) for a in AMPLITUDES[::-1] for s in SEEDS]
    jobs+=[(s,.63,x,y) for x,y in RANGES for s in SEEDS]
    if args.moderate:
        jobs=[(s,.504,x,y) for x,y in RANGES for s in SEEDS]
        jobs+=[(s,a,.10,.90) for a in (.441,.567) for s in SEEDS]
    run(one,jobs,args.destination,args.workers,25)
