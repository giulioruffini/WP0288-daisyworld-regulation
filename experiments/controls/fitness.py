"""Rare descendants and the temperature response after reducing the middle group."""
import argparse
import csv
from pathlib import Path
import numpy as np
from groups import cut,without_middle,study
from replay import run,HERE,sw,TARGET

FRACTION=.01
N_RARE=80
PERIOD=60


def state(parts,arm):
    x,y,z=parts
    if arm=="outer":
        a=without_middle(parts)
        marks=np.zeros(sw.N,dtype=bool)
    elif arm=="intact":
        a=np.concatenate(parts)
        marks=np.zeros(sw.N,dtype=bool)
        marks[len(x):len(x)+len(y)]=True
    else:
        # Keep an integer number at the former middle mean. Spread its other
        # sites between the outer groups by the same rule as in groups.py.
        a=np.r_[without_middle((x,np.full(len(y)-N_RARE,y.mean()),z)),
                np.full(N_RARE,y.mean())]
        marks=np.arange(sw.N)>=sw.N-N_RARE
    idx=np.argsort(a)
    return a[idx],marks[idx]


def follow(a,labels,rng,sequence,held,middle):
    initial=labels.sum()
    stats=dict(begin=initial)
    T=np.empty(len(sequence))
    missed=np.zeros(len(sequence),dtype=int)
    gain=np.zeros(len(sequence))
    m=[]
    for j,L in enumerate(sequence):
        prior=len(m)
        val=sw.update(a,L,rng,False,labels=labels,observations=m)
        if val is None:
            missed[j]=1
            T[j]=(sw.S*L*(1.-a.mean())/sw.SIG)**.25
            gain[j]=np.nan
        else:
            assert len(m)==prior+1
            A,T[j],mean_weight=m[-1]
            w=max(0.,1-sw.K*(T[j]+sw.Q*(A-middle)-TARGET)**2)
            gain[j]=np.log1p(sw.D/sw.N*(w/mean_weight-1.))
        if j+1 in (60,180,360,720):
            end=(j+1)//60
            stats["count"+str(end)]=int(labels.sum())
            stats["miss"+str(end)]=int(missed[:j+1].sum())
            stats["rms"+str(end)]=float(np.mean((T[j+1-60:j+1]-TARGET)**2)**.5)
            stats["log"+str(end)]=float(gain[j+1-60:j+1].sum()) if not missed[j+1-60:j+1].any() else None
    h=held[:60]
    for name,q in (("ramps",h<0),("holds",h>=0)):
        stats["log_"+name]=float(gain[:60][q].sum()) if not missed[:60][q].any() else None
    return stats


def replay(job):
    n,seed,phases=job
    shape,held,_=study.staircase_fixed(n,60)
    t=np.arange(92*60)
    light=sw.L0+.63*np.minimum(1.,(t//60)/28)*np.tile(shape,92)
    x=np.full(sw.N,sw.OPT)
    rng=np.random.default_rng(2000+seed)
    out=[]
    for j,L in enumerate(light[:81*60]):
        ph=j-80*60
        if ph in phases:
            levels=np.roll(np.tile(sw.L0+.63*shape,12),-ph)
            labels=np.roll(np.tile(held,12),-ph)
            np.testing.assert_array_equal(levels[:60],light[j:j+60])
            parts=cut(x)
            assert parts is not None
            for arm in ("intact","outer","rare"):
                a,marks=state(parts,arm)
                assert a.size==sw.N and abs(a.mean()-x.mean())<1.e-12
                rnd=np.random.default_rng([288,7017,seed,ph,n])
                stats=follow(a,marks,rnd,levels,labels,parts[1].mean())
                out.append(dict(levels=n,seed=seed,phase=ph,arm=arm,**stats))
        if sw.update(x,L,rng,True) is None:raise AssertionError
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--source",type=Path,default=HERE/"data/removal.csv")
    args=p.parse_args()
    states={}
    with args.source.open() as f:
        for x in csv.DictReader(f):
            if x["arm"]=="intact":
                states.setdefault((int(x["levels"]),int(x["seed"])),[]).append(int(x["phase"]))
    assert len(states)==77
    run(replay,[(n,s,phases) for (n,s),phases in states.items()],args.destination,args.workers)
