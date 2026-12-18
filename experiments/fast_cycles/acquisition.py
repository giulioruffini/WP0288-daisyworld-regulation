"""Replay each training trajectory. Step probes on copies never change training."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import numpy as np
from residual import seeds, write, step, get_start, polarization
from switch import snapshot, start

def run(seed):
    rows=[]
    def visit(i,a):
        if i%30: return
        s=snapshot(a,i)
        rows.append(dict(seed=seed,time=i,split=s['split'],depth=s['score'],mean=s["mean"],
                         sd=s["sd"],pol=polarization(a,.5),**step(a,seed)))
    a,*_,end=start(seed,"gradual",True,observe=visit)
    assert end==1380 and np.array_equal(a,get_start((30,seed))[1])
    visit(end,a)
    with (Path(__file__).resolve().parents[2]/"src/daisyworld/data/gray/season_scores.csv").open() as fp:
        row=next(r for r in csv.DictReader(fp) if r["key"]=="gradual_"+str(seed))
    for j,r in enumerate(rows[1:],1):
        assert r['depth']==float(row["season_"+str(j)])
    return rows

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    opt=ap.parse_args()
    opt.folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(5) as pool:
        rows=[r for block in pool.map(run,sorted(seeds(30))) for r in block]
    write(opt.folder,"learning",rows)
    for var,limit in [('split',.5),('pol',.5),('matched2',-4.45),('matched5',-4.45)]:
        sign=1 if limit>0 else -1
        a=np.array([r[var] for r in rows]).reshape(-1,47)*sign
        t=np.arange(47)*30
        print(var,"first persistent",np.percentile(30*np.max(np.where(a<=limit,t/30+1,0),axis=1),[0,10,50,90,100]))
        print('medians',np.median(a,axis=0)[::5]*sign)
