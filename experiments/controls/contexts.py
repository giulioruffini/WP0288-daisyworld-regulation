"""Cross the thermal time with the period. Change vacancy filling and input timing separately."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
from replay import ARCHIVE,STEPS,sw,run,simulate,starting
import heat_budget as heat

THERMAL=(0.,.25,.5,1.,2.,3.,5.,8.,12.,20.,30.)
PERIODS=(10,12,15,20,23,30,46,60,92,115,138)
HOLD=(2,5,10,20,60)
AMPLITUDE=(.24,.28,.36)


def budget(job):
    reference,p,tau=job
    assert STEPS%p==0
    row,_=heat.simulate((reference,"budget",tau,p,0))
    return [row]


def telegraph(job):
    seed,h=job
    out=[]
    t=np.arange(STEPS)
    source=np.random.default_rng([288,7641,seed,h])
    initial=source.choice([-1,1])
    change=source.random(STEPS)<1./h
    change[0]=False
    signs=initial*np.where(np.cumsum(change)%2==0,1,-1)
    square=initial*np.where((t//h)%2==0,1,-1)
    for kind,levels in (("fixed",square),("random",signs)):
        for amp in AMPLITUDE:
            a,_,rng=starting(seed,"gradual")
            L=sw.L0+amp*np.minimum(t/840.,1.)*levels
            row=simulate(a,L,rng,seed)
            out.append(dict(seed=seed,kind=kind,dwell=h,amplitude=amp,initial_sign=initial,
                            changes=int(np.count_nonzero(np.diff(levels))),
                            bright_fraction=np.mean(levels>0),**row))
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("budget","ground","telegraph"))
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    if args.destination.exists():raise FileExistsError(args.destination)
    if args.study=="ground":
        import sites
        out=[]
        start=time.monotonic()
        with ThreadPoolExecutor(args.workers) as pool:
            for a in (.36,.63):
                for i in range(11):
                    jobs=[(a,i/10,s) for s in range(1,41)]
                    out.extend(row for row,_,_ in pool.map(sites.run,jobs))
                    print(len(out),"results,",round(time.monotonic()-start,1),"s",flush=True)
        sw.write_csv(args.destination,out)
    elif args.study=="budget":
        with (ARCHIVE/"status.csv").open() as f:
            seeds=[r for r in csv.DictReader(f) if r["history"]=="gradual"][:24]
        jobs=[(s,p,t) for p in PERIODS for t in THERMAL for s in seeds]
        run(budget,jobs,args.destination,args.workers,264)
    else:
        jobs=[(s,h) for s in range(307,347) for h in HOLD]
        run(telegraph,jobs,args.destination,args.workers,20)
