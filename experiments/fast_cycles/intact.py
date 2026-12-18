"""Probe the unmodified shade set, allowing an ordinary transition at mean irradiance."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from residual import (HERE, update, snapshot, seeds, polarization, get_start, L0, N, YEARS, D,
                      SETTINGS, RES, TOPT, S, SIG, write)
from switch import start


def probe(a,seed,where,t):
    b=a.copy()
    row=dict(seed=seed,condition=where,time=t,original=a.mean(),p0=polarization(a,.5))
    rng=np.random.default_rng([288,seed,52088])
    for j in range(10):
        if update(b,L0,rng,False) is None:
            row.update(settling=j,complete=0)
            return row
    row.update(settling=10)
    row.update(mean=b.mean(),sd=b.std(),pol=polarization(b,.5),split=snapshot(b,t)['split'])
    traces=[]
    for sign in (-1,1):
        x=b.copy()
        L=L0*(1.+.12*sign)
        tr=[(S*L*(1-x.mean())/SIG)**.25]
        rng=np.random.default_rng([288,seed,52089])
        for j in range(10):
            if update(x,L,rng,False) is None: break
            tr.append((S*L*(1-x.mean())/SIG)**.25)
        traces.append(tr)
    row.update(complete=sum(len(tr)==11 for tr in traces))
    for j in range(11):
        row["error"+str(j)]=np.sqrt(np.mean([(tr[j]-TOPT)**2 for tr in traces])) if all(len(tr)>j for tr in traces) else None
    # A uniform population at b.mean() with exact copies has constant albedo.
    row["min_control_weight"]=min(1.-.003265*(tr[0]-TOPT)**2 for tr in traces)
    return row


def run(seed):
    rows=[]
    def visit(i,a):
        if i%30==0: rows.append(probe(a,seed,"training",i))
    a,*_,end=start(seed,"gradual",True,observe=visit)
    assert end==1380 and np.array_equal(a,get_start((30,seed))[1])
    visit(end,a)
    with (HERE/"data/residual.csv").open() as fp:
        old={r['condition']:r for r in csv.DictReader(fp)
             if int(r['seed'])==seed and r["kind"]=="direct" and float(r["phase"])==0.}
    for config in ('year','decade','flat','weakY','weakD','storedY','storedD','both','smallD'):
        b=a.copy()
        y,d,tau=SETTINGS[config]
        hist=np.zeros((1+YEARS//10,30)); s=np.zeros((len(hist),4))
        profile=np.zeros((10*D,3)); record=np.zeros(3)
        assert RES(b,seed,y,d,tau,0.,YEARS,hist,s,profile,record)==0
        assert np.isclose(b.mean(),float(old[config]['end_A']),rtol=0.,atol=2.e-10)
        assert np.isclose(b.std(),float(old[config]['sd']),rtol=0.,atol=2.e-10)
        rows.append(probe(b,seed,config,YEARS))
    return rows

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    opt=ap.parse_args()
    opt.folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(5) as pool:
        rows=[r for block in pool.map(run,sorted(seeds(30))) for r in block]
    write(opt.folder,"intact",rows)
    for k in ["training"]+list(SETTINGS):
        block=[r for r in rows if r["condition"]==k and r["time"]>=1380]
        print(k,sum(r["complete"]==2 for r in block),
              *(round(np.nanmedian([r[f] if r.get(f) is not None else np.nan for r in block]),4)
                for f in ["pol","error0","error1","error2","error5","error10"]))
