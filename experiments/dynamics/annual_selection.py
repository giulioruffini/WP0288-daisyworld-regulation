"""Two ways to assign reproductive opportunities during a fast seasonal cycle."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from seasonal import (prepare, ROOT, RATE, CUTOFF, TOPT, S, SIG, K, Q, L0,
                      BAND, LEVELS, stats, write_csv, OPT)


def allocation(job):
    m,kind,cells,nodes,seed=job
    a,y,kernel,width=prepare(cells,"exposed",seed)
    assert abs(y.sum()-1.)<1.e-12
    levels=L0+m*np.sin(2*np.pi*np.arange(nodes)/nodes)
    min_total=1.
    for _ in range(3600):
        A=a@y
        offset=(S*levels*(1-A)/SIG)**.25-TOPT+Q*A
        w=np.maximum(0.,1.-K*(offset[:,None]-Q*a)**2)
        total=w@y
        min_total=min(min_total,total.min())
        if kind=="pooled":
            recruits=y*w.mean(axis=0)/total.mean()
        else:
            assert total.min()>CUTOFF
            recruits=y*((1./total)@w)/nodes
        y=(1.-RATE)*y+RATE*(kernel@recruits)
        assert abs(y.sum()-1.)<1.e-10
    return dict(amp=m,method=kind,cells=cells,nodes=nodes,seed=seed,
                min_weight=min_total,**stats(a,y))


def identity():
    d=K**-.5
    def expected(B):
        if B<d:
            return -2*K
        return 4*K/np.pi*(d/np.sqrt(B*B-d*d)-np.arcsin(d/B))
    for B in (12.,16.,18.,20.,22.,24.):
        x=B*np.sin(2*np.pi*np.arange(1<<20)/(1<<20))
        def G(offset):
            return np.maximum(0.,1.-K*(x+offset)**2).mean()
        h=.01
        curvature=(G(h)+G(-h)-2*G(0))/h**2
        assert abs(curvature-expected(B))<2.e-6
    print("Clipped quadratic checked for six temperature amplitudes.")


def span(m):
    # Minimum radiatively required albedo excursion for two criteria.
    def required(b):
        return max(0.,SIG/S*((TOPT-b)**4/(L0-m)-(TOPT+b)**4/(L0+m)))
    return dict(amp=m,excursion=required(0),band=required(BAND),
                yearscale_exact=4*np.arctanh(required(0))/RATE,
                yearscale_band=4*np.arctanh(required(BAND))/RATE)


def run(folder,workers):
    identity()
    jobs=[(m,k,200,256,7) for m in LEVELS for k in ("pooled","by_phase")]
    jobs.extend((m,k,400,512,7) for m in (.27,.36) for k in ("pooled","by_phase"))
    rows=[]
    with ThreadPoolExecutor(workers) as pool:
        for r in pool.map(allocation,jobs):
            print(r["amp"],r["method"],r["cells"],round(r["pol"],4),r["split"],flush=True)
            rows.append(r)
    write_csv(folder/"pooled.csv",rows)
    write_csv(folder/"bounds.csv",[span(m) for m in LEVELS])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.out,args.workers)
