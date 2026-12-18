"""Free response under the same radiative law as the test from gray."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from math import exp, log, sqrt
from pathlib import Path
import time
import numpy as np
from heat_budget import (HERE, RAW, L0, N, D, Q, TOPT, K, SIG, S, forcing, balance,
                         replacement, snapshot, write_csv)

GAINS=HERE.parent/"timing/data/gains.csv"
LENGTH=3600
PAIR_TAUS=(0.,1.,5.,12.,20.,30.)
HISTORY_TAUS=(0.,1.,5.,12.,30.)


def spectral(T):
    n=len(T)
    sd=T.std()
    if sd<1.e-7:
        return None,None
    fr=np.abs(np.fft.rfft((T-T.mean())*np.hanning(n)))**2
    fr[0]=0.
    k=np.argmax(fr)
    return n/k,fr[max(0,k-2):k+3].sum()/fr.sum()


def expected(A,T,d,l,tau):
    p=(A-d)/(l-d)
    wd=max(0.,1.-K*(T+Q*(A-d)-TOPT)**2)
    wl=max(0.,1.-K*(T+Q*(A-l)-TOPT)**2)
    mean=(1-p)*wd+p*wl
    if mean<1.e-12:
        raise ArithmeticError("No potential parent")
    new=A+(D/N)*(l-d)*p*(1-p)*(wl-wd)/mean
    return new,balance(T,L0,new,tau)


def pair(row,tau):
    d,l,A,T,chi,c=(row[k] for k in ("dark","light","albedo","temp","chi","c"))
    h=exp(-(T/TOPT)**3/tau) if tau else 0.
    b=1.+chi*Q
    crit=(T/TOPT)**3/log(b)
    J=np.array([[b,chi],[-(1.-h)*c*b,h-(1.-h)*c*chi]])
    point=np.array([A,T])
    def f(z):
        return np.array(expected(*z,d,l,tau))
    assert np.max(abs(f(point)-point))<1.e-10
    finite=np.column_stack([(f(point+x)-f(point-x))/(2*max(x)) for x in np.diag([1.e-6,1.e-4])])
    assert np.max(abs(J-finite))<1.e-6
    roots=np.linalg.eigvals(J)
    assert (max(abs(roots))<1.)==(tau<crit)
    a,t=A,T+.1
    data=np.zeros((6000,2))
    stop=len(data)
    for j in range(len(data)):
        data[j]=a,t
        try:
            a,t=expected(a,t,d,l,tau)
        except ArithmeticError:
            stop=j+1
            break
    out=dict(seed=int(row["seed"]),tau=tau,threshold=crit,threshold_local=1./log(b),
             continuous_local=1./(b-1.),det=h*b,trace=J.trace(),
             modulus=max(abs(roots)),imag=max(roots.imag),steps=stop)
    if stop==len(data):
        t=data[-1800:,1]
        p,conc=spectral(t)
        phase=np.where((t[:-1]<T)&(t[1:]>=T))[0]
        span=None
        if t.std()>.01 and len(phase)>8:
            crosses=phase+(T-t[phase])/(t[phase+1]-t[phase])
            span=np.diff(crosses).mean()
        out.update(low=t.min(),high=t.max(),rms=t.std(),period=span,fourier=p,power=conc,
                   rms_early=data[1800:3600,1].std())
    return out, data[:stop]


def simulate(job):
    seed,kind,tau=job
    if kind=="throughout":
        rng,a,levels=forcing(seed,"gradual")
        T=TOPT
        for L in levels:
            A=a.mean()
            T=balance(T,L,A,tau)
            if not replacement(a,A,T,rng,True):
                return dict(seed=seed,tau=tau,kind=kind,entered=0),None
    else:
        with np.load(RAW/"trajectories.npz") as z:
            a=z[f"gradual_{seed}_population"]
            T=float(z[f"gradual_{seed}_T"][-1])
        if kind=="pair":
            a=np.where(a<.5,a[a<.5].mean(),a[a>=.5].mean())
    rng=np.random.default_rng([288,seed,202])
    series=np.empty((LENGTH,2))
    out=dict(seed=seed,tau=tau,kind=kind,entered=1,T0=T,A0=a.mean())
    n=0
    for j in range(LENGTH):
        A=a.mean()
        T=balance(T,L0,A,tau)
        if not replacement(a,A,T,rng,kind in ("mutation","throughout")):
            break
        series[j]=T,A
        n+=1
    out.update(steps=n,alive=int(n==LENGTH))
    if n==LENGTH:
        values=snapshot(a,n)
        t=series[n//2:,0]
        p,concentration=spectral(t)
        out.update(split=values['split'],gray=values['returned'],sd=values['sd'],
                   sd_T=t.std(),late_sd=series[-360:,0].std(),early_sd=series[:360,0].std(),
                   sd_A=series[n//2:,1].std(),period=p,concentration=concentration)
        if tau==0.:
            with np.load(RAW/"trajectories.npz") as z:
                assert np.array_equal(np.histogram(a,100,range=(0,1))[0],z[f"gradual_{seed}_constant"][-1])
    return out,series[:n] if seed==7 else None


def main(args):
    with GAINS.open() as f:
        rows=[{k:float(v) for k,v in x.items()} for x in csv.DictReader(f)]
    assert len(rows)==83
    seeds=[int(r["seed"]) for r in rows]
    folder=args.folder
    folder.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    curves={}
    fixed=[]
    for tau in PAIR_TAUS:
        for x in rows:
            r,s=pair(x,tau)
            fixed.append(r)
            if int(x['seed'])==7:
                curves["det_"+str(tau)]=s
                print("pair",tau,r["threshold"],r.get("rms"),r.get("period"),flush=True)
    write_csv(folder/"free_pairs.csv",fixed)
    stats=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for kind,tau in [(k,30.) for k in ("pair","copy","mutation")]+[("throughout",t) for t in HISTORY_TAUS]:
            jobs=[(s,kind,tau) for s in (range(7,107) if kind=="throughout" else seeds)]
            results=list(pool.map(simulate,jobs))
            for r,s in results:
                stats.append(r)
                if s is not None:
                    curves[kind+"_"+str(tau)]=s
            print("%.1f"%(time.monotonic()-t0),kind,tau,
                  *(sum(r.get(k,0) for r,s in results) for k in ("entered","alive","split","gray")),
                  *(round(float(np.median(v)),3) if (v:=[r[k] for r,s in results if r.get(k)!=None]) else None
                    for k in ("sd_T","early_sd","late_sd","concentration")),flush=True)
            write_csv(folder/"free_population.csv",stats)
    np.savez_compressed(folder/"free_examples.npz",**curves)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--workers",type=int,default=4)
    main(ap.parse_args())
