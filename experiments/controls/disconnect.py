"""Interrupt temperature feedback after a split, then restore it on the same planet."""
from pathlib import Path
import argparse
import csv
import numpy as np
from coupled import rule
from replay import ARCHIVE, LAST, sw, run, starting, digest, STEPS

def temp(A,L):
    return (sw.S*L*(1.-A)/sw.SIG)**.25

def error(t):
    return float(np.mean((np.array(t)-sw.TOPT)**2)**.5)

def cycle_block(a,levels,k,seed,repeat,mutate):
    """Observe T and the population before each update and at the final boundary."""
    rng=np.random.default_rng([288,seed,77100+repeat])
    evolve=rule(k)
    A=np.empty(LAST)
    missed=np.zeros(LAST,dtype=int)
    depth=np.empty(LAST)
    for i,L in enumerate(levels):
        A[i]=a.mean()
        missed[i]=evolve(a,L,rng,mutate) is None
        depth[i]=sw.distribution(a)[0]
    T=temp(A,levels)
    T0=temp(sw.OPT,levels)
    m=LAST//3
    return dict(sha256=digest(a),split=int(depth[-1]>.35),
                split_steps=int((depth>.35).sum()),depth_min=depth.min(),
                sd=a.std(),mean=a.mean(),missed=int(missed.sum()),
                rms=error(T),gray=error(T0),first=error(T[:sw.PERIOD]),
                last6=error(T[-m:]),gray6=error(T0[-m:]),
                firstmiss=int(np.argmax(missed)) if missed.any() else LAST)

def steps(a,k,seed):
    """Use one common, closed preparation. Change feedback only when the step starts."""
    x=a.copy()
    rng=np.random.default_rng([288,seed,52088])
    for _ in range(10):
        assert sw.update(x,sw.L0,rng,False) is not None
    samples=[]
    no_parent=0
    evolve=rule(k)
    for sign in (-1,1):
        a1=x.copy()
        L=sw.L0*(1.+.12*sign)
        rng=np.random.default_rng([288,seed,52089])
        readings=[temp(a1.mean(),L)]
        for _ in range(30):
            if evolve(a1,L,rng,False) is None:
                no_parent+=1
            readings.append(temp(a1.mean(),L))
        samples.append(readings)
    E=np.sqrt(np.mean((np.asarray(samples)-sw.TOPT)**2,axis=0))
    return dict(no_parent=no_parent,**{f"E{j}":v for j,v in enumerate(E)},
                dim2=samples[0][2],bright2=samples[1][2],dim10=samples[0][10],
                bright10=samples[1][10])

def one(seed):
    with np.load(ARCHIVE/"trajectories.npz") as z:
        origin=z[f"gradual_{seed}_population"]
        levels=z[f"gradual_{seed}_L"]
    assert np.array_equal(starting(seed,"gradual")[1][-LAST:],levels)
    assert sw.snapshot(origin,STEPS)["split"]
    rows=[]
    for signal in ("closed","gray","separate"):
        test=steps(origin,signal,seed)
        for mutate in (True,False):
            state=origin.copy()
            for b,k in enumerate((signal,"closed")):
                rec=cycle_block(state,levels,k,seed,b,mutate)
                rows.append(dict(seed=seed,signal=signal,mutate=int(mutate),
                                 block=b+1,**rec,**test))
    return rows

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    with (ARCHIVE/"status.csv").open() as f:
        seeds=[int(r["seed"]) for r in csv.DictReader(f) if r["history"]=="gradual"
               and r["established"]=="1"]
    run(one,seeds,args.destination,args.workers,8)
