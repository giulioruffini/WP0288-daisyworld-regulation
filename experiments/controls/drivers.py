"""An imposed anomaly in net heat flux and an equally strong change in starlight."""
from pathlib import Path
import argparse
import csv
import numpy as np
from replay import run,sw,ARCHIVE,digest,TARGET

RUNS=(("light",.12,0.),("mixed",.06,.06),("heat",0.,.12),("cancel",.06,-.06))


def simulate(seed):
    with np.load(ARCHIVE/"trajectories.npz") as archive:
        prep=archive[f"gradual_{seed}_population"]
    rng=np.random.default_rng([288,seed,52088])
    for _ in range(10):
        if sw.update(prep,sw.L0,rng,False) is None:raise AssertionError
    B=prep.mean()
    A0=1-B
    I=sw.S*sw.L0
    out=[]
    for sign in (-1,1):
        for kind,short,long in RUNS:
            a=prep.copy()
            ell,h=sign*short,sign*long
            H=I*h*A0
            rnd=np.random.default_rng([288,seed,52089])
            record={}
            for step in range(11):
                A=a.mean()
                power=I*(1+ell)*(1-A)+H
                # Evaluate the common first flux in identical floating point order.
                level=sw.L0*(1.+(ell+h)) if step==0 else sw.L0*((1.+ell)+h*A0/(1-A))
                assert power>0 and abs(sw.S*level*(1.-A)-power)<1.e-10
                T=(sw.S*level*(1-A)/sw.SIG)**.25
                if step in (0,1,2,10):
                    record["T"+str(step)]=T
                    record["A"+str(step)]=A
                if step==1:record["first_hash"]=digest(a)
                if step<10 and sw.update(a,level,rnd,False) is None:raise AssertionError
            # A physical observer can infer the two fixed contributions if A changes.
            delta=B-record["A1"]
            if abs(delta)<1e-12:raise AssertionError
            def recover(T0,T1):
                stellar=sw.SIG*(T1**4-T0**4)/delta
                return stellar/I-1.,sw.SIG*T0**4-stellar*A0
            est= recover(record["T0"],record["T1"])
            coarse=recover(round(record["T0"]),round(record["T1"]))
            out.append(dict(seed=seed,kind=kind,sign=sign,ell=ell,h=h,flux=H,
                            ell_est=est[0],flux_est=est[1],ell_1K=coarse[0],flux_1K=coarse[1],
                            **record))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    with (ARCHIVE/"status.csv").open() as f:
        seeds=[int(r["seed"]) for r in csv.DictReader(f) if r["history"]=="gradual"
               and r["established"]=="1"]
    run(simulate,seeds,args.destination,args.workers)
