"""Independently replay 384 held-out random light histories."""
import argparse
import csv
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from replay import HERE
sys.path.insert(0,str(HERE.parent/"checks"/"dwell_states"))
import search
from search import study, switch as sw


def run(row):
    n,m,h,s=map(int,(row["levels"],row["ramp"],row["hold"],row["seed"]))
    width=float(row["total"])
    ratio=width**(1/(n-1))
    assert ratio==float(row["ratio"]) and float(row["q"])==20
    draws = np.random.default_rng([2026,1217,7,n,m,h,int(1000*ratio),s,20])
    phase,held=search.sequence(n,h,m,draws)
    # Construct and measure the record separately from the discovery search.
    light=np.array([sw.L0*ratio**(step*min(1.0,i/1800)) for i,step in enumerate(phase)])
    pop=np.full(sw.N,sw.OPT)
    nmiss=0
    nlate=0
    late=4560
    record=[]
    sizes=[]
    missed=[]
    for j,L in enumerate(light):
        if j>=late:
            hist=np.histogram(pop,40,(0.,1.))[0]
            sizes.append(len(study.present(hist)))
            if held[j]>=0 and j+1<len(held) and held[j+1]<0:
                record.append((int(held[j]),pop.mean()))
        if sw.update(pop,L,draws,True) is None:
            nmiss+=1
            nlate+=j>=late
            missed.append(j)
    # Train the readout in the first half, then use it in the second.
    half=len(record)//2
    centers=[np.mean([a for i,a in record[:half] if i==k]) for k in range(n)]
    right=sum(k==np.argmin(np.abs(np.asarray(centers)-a)) for k,a in record[half:])
    assert nmiss/len(light)==float(row["skipped"])
    assert int(np.argmax(np.bincount(sizes)))==int(row["usual"])
    assert sizes.count(n)/len(sizes)==float(row["exact"])
    assert right/(len(record)-half)==float(row["reading"])
    return dict(**row,missed_updates=nmiss,late_missed=nlate,n_test=len(record)-half,
                correct=right,first_miss=missed[0] if nmiss else len(light))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    with (Path(search.__file__).parent/"confirm.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==384
    if args.destination.exists(): raise FileExistsError(args.destination)
    out=[]
    t=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,r in enumerate(pool.map(run,rows),1):
            out.append(r)
            if i==1 or i%24==0:
                print(i,"histories verified after",round(time.monotonic()-t,1),"s",flush=True)
    sw.write_csv(args.destination,out)
