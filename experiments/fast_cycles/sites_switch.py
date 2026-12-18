"""Replay each area history and branch into 360 nominal lifetimes of residual forcing."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sites import I,F,V,ct,lib,N,brentq,L0,TOPT,S,SIG,distribution,write
from residual import HERE
evolve=ct.CDLL(str(lib)).reset_sites
evolve.argtypes=[I,F,F,F,F,I,F,I,V,V,V]
evolve.restype=I
years=3600
with (HERE/"data/sites.csv").open() as fp:
    source={(float(x["amp"]),float(x["h"]),int(x["seed"])):x for x in csv.DictReader(fp)}

def one(job):
    m,h,seed,a,p=job[:5]
    future=job[5] if len(job)>5 else h
    u0=1-.30*(1-h)
    def patch(x):
        A=.5+u0*(x-.5)
        return (S*L0*(1.-A)/SIG)**.25+20.*(A-x)
    founder=brentq(lambda x:patch(x)-TOPT,.50,.99)
    steps=years//p*40
    trace=np.zeros((46*40+steps+1,2))
    snapshots=np.zeros((41,N))
    info=np.empty(7)
    n=evolve(seed,m,h,future,founder,years,a,p,trace,snapshots,info)
    old=source[m,h,seed]
    assert n>=0 and int(old['survived'])==1 and np.all(trace>=0.) and np.max(trace)<=1.
    assert trace[46*40,0]==float(old["final"]) and info[6]/N==float(old["minimum"])
    assert info[5]==float(old["skipped"])
    occupied=snapshots>=0.
    assert n==occupied[-1].sum() and np.allclose(occupied.mean(axis=1),trace[-41:,0])
    assert np.abs(np.where(occupied,snapshots,.5).mean(axis=1)-trace[-41:,1]).max()<1.e-10
    late=trace[-1-steps//2:-1]
    row=dict(seed=seed,training=m,h=h,period=p,amp=a,minimum=info[0]/N,skipped=int(info[1]),
             replaced=int(info[2]),survived=int(n>0),final=n/N,cover=late[:,0].mean())
    nsplit=strength=final=rms=passive=std=gain=observed=reference=None
    if n:
        pops=[x[x>=0.] for x in snapshots]
        depths=[distribution(x)[0] for x in pops]
        nsplit=sum(d>.35 for d in depths[:-1])
        final=int(depths[-1]>.35)
        strength=np.median(depths[:-1])
        std=np.mean([x.std() for x in pops[:-1]])
        A=late[:,1].reshape(-1,40)
        L=L0+a*np.sin(2*np.pi*np.arange(40)/40)
        T=(S*L*(1.-A)/SIG)**.25
        fixed=(S*L*(1.-A.mean())/SIG)**.25
        rms=np.sqrt(np.mean((T-TOPT)**2))
        passive=np.sqrt(np.mean((fixed-TOPT)**2))
        if a:
            observed=abs(np.fft.rfft(T.mean(axis=0))[1])/20.
            reference=abs(np.fft.rfft(fixed)[1])/20.
            gain=observed/reference
    row.update(n_split=nsplit,depth=strength,end_split=final,sd=std,rmse=rms,fixed=passive,
               climate=observed,static=reference,gain=gain)
    return row

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    with ThreadPoolExecutor(5) as pool:
        for amp,h in [(.36,.5),(.63,.5),(.36,0.),(.36,1.),(.63,1.)]:
            for a,p in ((0.,10),(.36,1),(.36,10),(.15,1)):
                rows=list(pool.map(one,[(amp,h,seed,a,p) for seed in range(1,41)]))
                valid=[r for r in rows if r["survived"]]
                print(amp,h,a,p,len(valid),sum(r['n_split']==40 for r in valid),
                      sum(r['end_split'] for r in valid),
                      *[round(np.median([r[k] for r in valid]),5) if valid and valid[0][k] is not None else "-"
                        for k in ["n_split","cover","rmse","fixed","minimum","sd","gain","skipped"]],flush=True)
                records.extend(rows)
                write(folder,"sites_switch",records)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
