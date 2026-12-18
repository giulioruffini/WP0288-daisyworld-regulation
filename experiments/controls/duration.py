"""Retention versus acquisition under the same periodic light, with pauses."""
from pathlib import Path
import argparse
import csv
import numpy as np
from replay import ARCHIVE,sw,run,evaluate,digest

LENGTH=7200
CHECKS=(0,30,300,600,1380,1800,3600,5400,7200)
GRID={12:(.20,.24,.26,.28,.30,.32,.34,.36,.38,.40),
      30:(.28,.32,.36,.40,.44,.48,.52,.56,.60,.63)}


def one(job):
    seed,p,m,*phase=job
    offset=phase[0] if phase else 0.
    with np.load(ARCHIVE/"trajectories.npz") as archive:
        init=archive[f"gradual_{seed}_population"]
    L=sw.L0+m*np.sin(2*np.pi*(np.arange(LENGTH)+offset)/p)
    rows=[]
    for arm,a in (("exposed",init),("founder",np.full(sw.N,sw.OPT))):
        rng=np.random.default_rng([288,seed,6202])
        failures=0
        for j in range(LENGTH+1):
            if j in CHECKS:
                rows.append(dict(seed=seed,amplitude=m,period=p,arm=arm,updates=j,
                                 missed=failures,sha256=digest(a),**evaluate(a,seed)))
            if j<LENGTH and sw.update(a,L[j],rng,True) is None:
                failures+=1
    if phase:
        for row in rows:
            row["offset"]=offset
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--phase",action="store_true",help="Repeat short cycles at shifted sampling times.")
    args=p.parse_args()
    with (ARCHIVE/"status.csv").open() as f:
        seeds=[int(r["seed"]) for r in csv.DictReader(f) if r["history"]=="gradual"
               and r["established"]=="1"]
    jobs=[(s,p,m) for p in GRID for m in GRID[p] for s in
          (seeds if (p,m)==(12,.36) else seeds[:24])]
    if args.phase:
        jobs=[(s,12,a,h) for h in (.25,.5,.75) for a in (.32,.34,.36) for s in seeds[:24]]
    run(one,jobs,args.destination,args.workers,24)
