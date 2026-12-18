"""Replay the binary assay as growth senses different fractions of the change in albedo."""
from pathlib import Path
import argparse
import csv
import numpy as np
from replay import ARCHIVE, sw, run
from binary import LOW,HIGH,M,BLOCK,BAND,enter,words,temperature,classes

def one(job):
    seed,history=job
    with np.load(ARCHIVE/"trajectories.npz") as z:
        a0=enter(z[f"{history}_{seed}_population"],seed)
    key=f"{history}_{seed}_"
    with np.load(ARCHIVE/"binary.npz") as z:
        bits=z[key+"bits"]
        expectedA=z[key+"A"].reshape(-1)
        expectedT=z[key+"T"].reshape(-1)
    assert np.array_equal(bits,words("words.csv")[seed])
    levels=np.repeat(np.where(bits==1,HIGH,LOW),BLOCK)
    B=a0.mean()
    rows=[]
    for fraction in (1.,.75,.50,.25,0.):
        x=a0.copy()
        rng=np.random.default_rng([20261216,seed,2])
        A=np.full(M*BLOCK,np.nan)
        T=np.full(M*BLOCK,np.nan)
        completed=0
        for t,L in enumerate(levels):
            A[t]=x.mean()
            T[t]=temperature(A[t],L)
            sensed=A[t] if fraction==1. else B+fraction*(A[t]-B)
            local=temperature(sensed,L)+sw.Q*(A[t]-x)
            w=np.maximum(0.,1.-sw.K*(local-sw.TOPT)**2)
            total=w.sum()
            if total<1.e-9:break
            blocked=rng.choice(sw.N,sw.D,replace=False)
            births=rng.choice(sw.N,sw.D,p=w/total)
            x[blocked]=np.clip(x[births]+rng.normal(0,sw.MUT,sw.D),0.,1.)
            completed+=1
        if fraction==1.:
            np.testing.assert_array_equal(A,expectedA)
            np.testing.assert_array_equal(T,expectedT)
        assert np.array_equal(A[:2],expectedA[:2])
        n=completed//BLOCK
        endpoints=slice(BLOCK-1,n*BLOCK,BLOCK)
        y=A[endpoints]
        temp=T[endpoints]
        sign=(y>sw.OPT)
        band=classes(temp)==1
        match=sign==bits[:n]
        rows.append(dict(seed=seed,history=history,fraction=fraction,steps=completed,
             complete=int(completed==M*BLOCK),ends=n,in_band=int(band.sum()),
             decoded=int(match.sum()),decoded_outside=int((match&~band).sum()),
             wrong_inside=int((~match&band).sum()),first_error=int(not match[0]) if n else None,
             rms=np.mean((temp-sw.TOPT)**2)**.5 if n else None,
             initial=B,minimum=y.min() if n else None,maximum=y.max() if n else None))
    return rows

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    with (ARCHIVE/"status.csv").open() as f:
        jobs=[(int(r["seed"]),r["history"]) for r in csv.DictReader(f) if r["established"]=="1"]
    assert len(jobs)==108
    run(one,jobs,args.destination,args.workers,6)
