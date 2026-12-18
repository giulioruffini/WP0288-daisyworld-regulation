"""Hold the albedo entering growth at its own pre-step value on paired copies."""
from pathlib import Path
import argparse
import csv
import numpy as np
from replay import ARCHIVE, sw, run, digest
from disconnect import temp

def one(seed):
    with np.load(ARCHIVE/"trajectories.npz") as z:
        x=z[f"gradual_{seed}_population"]
    rng=np.random.default_rng([288,seed,52088])
    for _ in range(10):
        assert sw.update(x,sw.L0,rng,False) is not None
    original=x.mean()
    rows=[]
    for sign in (-1,1):
        L=sw.L0*(1.+.12*sign)
        for signal in ("closed","held","local","return"):
            a=x.copy()
            rng=np.random.default_rng([288,seed,52089])
            for i in range(11):
                connected=signal=="closed" or (signal=="return" and i>=2)
                A=a.mean()
                B=A if connected else original
                C=original if signal=="local" else A
                T=temp(A,L)
                common=temp(B,L)
                w=np.maximum(0.,1.-sw.K*(common+sw.Q*(C-a)-sw.TOPT)**2)
                wsum=w.sum()
                assert wsum>=1.e-9
                light=a>=.5
                row=dict(seed=seed,sign=sign,signal=signal,step=i,A=A,T=T,
                         T_growth=common,light_share=light.mean(),parent_share=w[light].sum()/wsum,
                         mean_weight=wsum/sw.N,expected_delta=(sw.D/sw.N)*(a@w/wsum-A),
                         fingerprint=digest(a) if i<3 else "")
                rows.append(row)
                if i==10:break
                deaths=rng.choice(sw.N,sw.D,replace=False)
                parents=rng.choice(sw.N,sw.D,p=w/wsum)
                rng.normal(0,sw.MUT,sw.D)  # same stream with mutation suppressed
                a[deaths]=a[parents]
    return rows

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    with (ARCHIVE/"status.csv").open() as f:
        seeds=[int(r["seed"]) for r in csv.DictReader(f) if r["history"]=="gradual"
               and r["established"]=="1"]
    run(one,seeds,args.destination,args.workers,16)
