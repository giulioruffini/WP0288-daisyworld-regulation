"""Delay three updates with deterministic replacement from the full distribution."""
from collections import deque
from pathlib import Path
import argparse
import numpy as np
from scipy.sparse import csr_matrix
from switch_period import HERE, get_start, seeds
from switch import K, Q, L0, N, D, S, SIG, TOPT, OPT
from aggregate import write
from seasonal import grid, stats

CHECK=3600
R=D/N


def initial(cells,seeds30):
    xt=np.array([get_start((30,i))[1] for i in seeds30])
    lo=np.minimum((xt*cells).astype(int),cells-1)
    w=xt*cells-lo
    y=np.zeros((cells+1,len(xt)))
    for i,(j,u) in enumerate(zip(lo,w)):
        y[:,i]=(np.bincount(j,1-u,minlength=cells+1)+np.bincount(j+1,u,minlength=cells+1))/N
    assert np.max(abs(np.linspace(0,1,cells+1)@y-xt.mean(axis=1)))<1.e-12
    return y


def run(cells,mutate,horizon,delay=3):
    identities=sorted(seeds(30))
    a,k,_=grid(cells)
    M=csr_matrix(k)
    x=initial(cells,identities)
    memory=deque([a@x]*delay)
    window=np.empty((360,len(identities)))
    weakest=np.ones(len(identities))
    records=[]
    traces=[]
    for t in range(horizon):
        A=a@x
        T=(S*L0*(1.-A)/SIG)**.25
        memory.append(A)
        old=memory.popleft()
        signal=(S*L0*(1.-old)/SIG)**.25
        diff=signal+Q*(old-a[:,None])-TOPT
        fertile=x*np.maximum(0.,1.-K*diff**2)
        b=fertile.sum(axis=0)
        weakest=np.minimum(weakest,b)
        assert np.all(b>1.e-9/N)
        parents=fertile/b
        births=M@parents if mutate else parents
        x=(1-R)*x+R*births
        window[t%360]=T
        if (t+1)%360==0:
            assert np.max(np.abs(x.sum(axis=0)-1))<1.e-12
            spread=window.std(axis=0)
            for i in (0,1):
                traces.append(dict(seed=identities[i],cells=cells,mutation=int(mutate),
                                   steps=t+1,sdT=spread[i],**stats(a,x[:,i])))
        if (t+1)%CHECK==0:
            for i,seed in enumerate(identities):
                s=stats(a,x[:,i])
                central=x[abs(a-OPT)<=.1,i].sum()
                records.append(dict(seed=seed,cells=cells,mutation=int(mutate),steps=t+1,
                                    sdT=spread[i],min_weight=weakest[i],central=central,
                                    gray=int(not s["split"] and abs(s["end_mean"]-OPT)<=.02
                                             and central>=.70),**s))
            block=records[-len(identities):]
            print(cells,mutate,t+1,round(float(np.median(spread)),5),int((spread>1.).sum()),
                  sum(r["split"] for r in block),sum(r["gray"] for r in block),flush=True)
    return records,traces


def main(args):
    args.out.mkdir(exist_ok=True,parents=True)
    records,traces=[],[]
    for cells in (200,400):
        for mutate in (True,False):
            r,t=run(cells,mutate,4*CHECK)
            records+=r
            traces+=t
            write(args.out/"delay_density.csv",records)
            write(args.out/"delay_density_trace.csv",traces)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=HERE/"data")
    main(ap.parse_args())
