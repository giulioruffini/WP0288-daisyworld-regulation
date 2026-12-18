"""Reciprocal tests of populations trained at two strengths of climate feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.special import softmax
import pandas as pd
from residual import SIG,S,L0,OPT,TOPT,N,write
from switch import K,Q
from seasonal import prepare,stats


def match(a,y):
    mask=y>0.
    ii=a[mask]
    t=np.log(y[mask])
    def tilt(lam): return softmax(t+lam*ii)
    lam=brentq(lambda x:tilt(x)@ii-OPT,-1000.,1000.)
    out=y.copy()
    out[mask]=tilt(lam)
    assert abs(out@a-OPT)<1.e-10
    return out,lam


def trial(spec):
    nc,amp,home,cutoff=spec
    a,y,m,width=prepare(nc,"gray",7)
    kernel=csr_matrix(m)
    def temp(z,rho,L):
        A=z@a
        return (S*L*(1.-OPT-rho*(A-OPT))/SIG)**.25
    def advance(z,rho,L,mutate):
        local=temp(z,rho,L)+Q*(z@a-a)
        w=z*np.maximum(0.,1.-K*(local-TOPT)**2)
        total=w.sum()
        if total<cutoff: return None,total
        born=kernel@w if mutate else w
        z=.9*z+.1*(born/total)
        assert abs(z.sum()-1.)<5.e-13 and z.min()>=0.
        return z,total

    low=1.
    failed=None
    for j in range(1380+10):
        L=L0+amp*min(1.,j/840.)*np.sin(2*np.pi*(j%30)/30) if j<1380 else L0
        y,w=advance(y,home,L,j<1380)
        low=min(low,w)
        if y is None:
            failed=j
            break
    row=dict(cells=nc,amp=amp,home=home,cutoff=cutoff,failed=failed,min_weight=low)
    if failed is None: row.update(stats(a,y))
    output=[]
    for tilt in (0,1):
        for away in (.7,1.):
            r={**row,"tilt":tilt,"test":away}
            if failed is None:
                z,lam=match(a,y) if tilt else (y.copy(),0.)
                v=stats(a,z)
                r.update(lam=lam,start=z@a,start_sd=v["sd"],start_pol=v["pol"])
                trace=[]
                for sign in (-1,1):
                    pop=z.copy()
                    L=L0*(1.+sign*.12)
                    errors=[temp(pop,away,L)-TOPT]
                    for _ in range(10):
                        pop,_=advance(pop,away,L,False)
                        if pop is None: break
                        errors.append(temp(pop,away,L)-TOPT)
                    trace.append(errors)
                if min(map(len,trace))==11:
                    errors=np.array(trace)
                    rmse=np.sqrt((errors**2).mean(axis=0))
                    r.update(step0=rmse[0],step1=rmse[1],step2=rmse[2],step10=rmse[10],
                             pooled=np.sqrt(np.mean(errors[:,1:]**2)))
                elif any(len(z)<11 for z in trace):
                    r.update(test_fail=min(map(len,trace))-1)
            output.append(r)
    return output


def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(n,a,h,c) for n in (200,400,800) for a in [.15,.27,.36,.45,.54,.63]
          for h in (.7,1.) for c in (1.e-9/N,1.e-5)]
    with ProcessPoolExecutor(4) as pool:
        out=[s for block in pool.map(trial,jobs) for s in block]
    d=pd.DataFrame(out)
    d.to_csv(folder/"coupling.csv",index=False)
    print(d[(d.cells==800)&(d.cutoff<1.e-6)&(d.tilt==1)]
          [["amp","home","failed","min_weight","start_sd","test","step1","step2","pooled"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    opt=ap.parse_args()
    main(opt.folder)
