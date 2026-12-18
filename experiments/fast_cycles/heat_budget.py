"""Evolve gray founders under the original forcing with finite heat capacity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from math import atan, exp
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "src/daisyworld"
sys.path.insert(0, str(CODE))
from switch import (N, D, K, Q, L0, MUT, PERIOD, AMP, OPT, TOPT, S, SIG,
                    weather, distribution, snapshot, write_csv)

RAW = CODE / "data/gray"
TIMES = (0., .25, .5, 1., 2., 3., 5., 8., 12., 20., 30., 60.)
CHECKS = (1., 3., 8., 20., 30.)
SETTINGS = [("budget",t) for t in TIMES] + [("relax",t) for t in CHECKS]
if not __debug__:
    raise RuntimeError("Enable numerical checks.")


def balance(T, L, A, tau, law="budget", dt=1.):
    """Advance with constant light and cover. tau is evaluated at TOPT."""
    eq = (S*L*(1.-A)/SIG)**.25
    if not tau:
        return eq
    if law=="relax":
        return eq+(T-eq)*exp(-dt/tau)
    if eq==0.:
        return T/(1.+.75*(T/TOPT)**3*dt/tau)**(1./3.)
    # For u=(eq-T)/(eq+T), log|u|+2 atan(u) falls linearly in time.
    u0=(eq-T)/(eq+T)
    delta=dt/tau*(eq/TOPT)**3
    u=u0*exp(-delta)
    for _ in range(12):
        v=u0*exp(2*(atan(u0)-atan(u))-delta)
        step=(u-v)/(1.+2.*v/(1.+u*u))
        u-=step
        if abs(step)<1.e-16:
            break
    assert abs(u-u0*exp(2*(atan(u0)-atan(u))-delta))<1.e-14
    return eq*(1.-u)/(1.+u)


def check_balance():
    from scipy.integrate import solve_ivp
    rng=np.random.default_rng(288)
    largest=0.
    for tau in TIMES[1:]:
        for _ in range(36):
            L,A,T=rng.uniform([.52,.04,205.],[2.05,.96,385.])
            C=4*SIG*TOPT**3*tau
            rhs=lambda t,y:(S*L*(1.-A)-SIG*y**4)/C
            s=solve_ivp(rhs,[0.,1.],[T],rtol=3e-13,atol=1.e-12,method="DOP853")
            assert s.success
            found=balance(T,L,A,tau)
            largest=max(largest,abs(s.y[0,-1]-found))
            again=balance(balance(T,L,A,tau,dt=.5),L,A,tau,dt=.5)
            assert abs(again-found)<1.e-10
            assert min(T,balance(T,L,A,0))<=found<=max(T,balance(T,L,A,0))
    assert largest<1.e-9,largest
    print("Nonlinear energy step, maximum error (K)",largest,flush=True)


def replacement(a, mean, T, rng, mutate, weights=None):
    # Draw parents from the full pre-replacement population, as in switch.update.
    if weights is None:
        local=T+Q*(mean-a)
        w=np.maximum(0.,1-K*(local-TOPT)**2)
    else:
        w=weights
    total=w.sum()
    if total<1.e-9:
        return False
    deaths=rng.choice(N,D,replace=False)
    parents=rng.choice(N,D,p=w/total)
    noise=rng.normal(0,MUT,D)
    a[deaths]=np.clip(a[parents]+noise,0,1) if mutate else a[parents]
    return True


def forcing(seed,history,period=PERIOD):
    rng=np.random.default_rng(seed)
    a=np.clip(rng.normal(OPT,.02,N),0,1)
    a.fill(OPT)
    t=np.arange(46*PERIOD)
    delay=(14 if history=="late" else 0)*PERIOD
    strength=AMP*np.clip((t-delay)/(28*PERIOD-delay),0,1)
    err=weather(rng.normal(0,1,len(t)),None)
    levels=(L0+strength*np.sin(2*np.pi*t/period))*(1+err)
    return rng,a,levels


def test(a,T,seed,tau,law,common):
    """Compare living and fixed copies from the same prepared thermal state."""
    b=a.copy()
    if common:
        tau=0.
    rng=np.random.default_rng([288,seed,52088])
    result=dict(prepared=0, measured=0, complete=0)
    for _ in range(10):
        A=b.mean()
        T=balance(T,L0,A,tau,law)
        if not replacement(b,A,T,rng,False):
            return result
    result.update(prepared=1, initial_A=b.mean(), initial_T=T)
    runs=[]
    for sign in (-1,1):
        x=b.copy()
        L=L0*(1.+.12*sign)
        rng=np.random.default_rng([288,seed,52089])
        living=fixed=T
        trace=[]
        for i in range(30):
            M=x.mean()
            living=balance(living,L,M,tau,law)
            fixed=balance(fixed,L,result["initial_A"],tau,law)
            trace.append((living,fixed))
            if i<29 and not replacement(x,M,living,rng,False):
                break
        runs.append(trace)
    n=min(map(len,runs))
    result.update(measured=n,complete=int(n==30))
    series=np.array([v[:n] for v in runs])-TOPT
    for j in (1,3,10,30):
        if j<=n:
            x,y=np.sqrt((series[:,j-1,:]**2).mean(axis=0))
            result.update({f"living{j}":x,f"fixed{j}":y})
            if j==1:
                assert x==y
            if j==3:
                result.update(halved=int(x<=.5*y))
    return result


def simulate(job):
    reference,law,tau=job[:3]
    period,nodes = job[3:] if len(job)>3 else (PERIOD,0)
    if nodes:
        points,weight=np.polynomial.legendre.leggauss(nodes)
        quad=list(zip((points+1.)/2.,weight/2.))
    seed=int(reference["seed"])
    name=reference["history"]
    rng,a,levels=forcing(seed,name,period)
    T=gray=TOPT
    series=np.full((len(levels),4),np.nan)
    extinct=None
    peaks=[]
    for t,L in enumerate(levels):
        gray=balance(gray,L,OPT,tau,law)
        series[t,0]=gray
        if extinct is not None:
            continue
        A=a.mean()
        weights=None
        if nodes and tau:
            weights=np.zeros(N)
            offset=Q*(A-a)
            for x,w in quad:
                local=balance(T,L,A,tau,law,dt=x)+offset
                weights+=w*np.maximum(0.,1.-K*(local-TOPT)**2)
        T=balance(T,L,A,tau,law)
        series[t,1:]=T,A,L
        if not replacement(a,A,T,rng,True,weights):
            extinct=t
        elif (t+1)%period==0:
            peaks.append(distribution(a)[0]>.35)
    alive=int(extinct is None)
    completed=len(levels) if alive else extinct
    row=dict(seed=seed,history=name,law=law,tau=tau,completed=completed,alive=alive)
    if len(job)>3:
        row.update(period=period,nodes=nodes)
    if tau==0. and period==PERIOD:
        assert alive==int(reference["established"]) and completed==int(reference["steps"])
        if alive:
            assert sha256(a.astype("<f8").tobytes()).hexdigest()==reference['sha256']
            with np.load(RAW/"trajectories.npz") as z:
                assert np.array_equal(series[-540:,1],z[f"{name}_{seed}_T"])
                assert np.array_equal(levels[-540:],z[f"{name}_{seed}_L"])
    rms=lambda v: np.sqrt(np.mean((v-TOPT)**2))
    late=series[-18*PERIOD:]
    row.update(passive=rms(late[:,0]),passive_ok=int(np.all(1.-K*(series[:,0]-TOPT)**2>0)))
    if alive:
        last=snapshot(a,completed)
        assert len(peaks)==len(levels)//period and last["split"]==peaks[-1]
        row.update(split=last["split"], sustained=int(all(peaks[-(540//period):])), gray=last["returned"],
                   sd=last["sd"], A=last["mean"], T=T, error=rms(late[:,1]),
                   temperature_span=np.ptp(late[:,1]), low=late[:,1].min(), high=late[:,1].max())
        for key,common in (("transfer",True),("own",False)):
            data=test(a,T,seed,tau,law,common)
            row.update({key+"_"+k:v for k,v in data.items()})
    return row, series if seed==7 and law=="budget" else None


def main(args):
    check_balance()
    if args.check_only:
        return
    t0=time.monotonic()
    with (RAW/"status.csv").open() as f:
        source=list(csv.DictReader(f))
    assert len(source)==200
    subset=sorted({int(r["seed"]) for r in source})[:args.limit]
    source=[r for r in source if int(r["seed"]) in subset]
    folder=args.folder
    folder.mkdir(exist_ok=True,parents=True)
    records,paths=[],{}
    with ProcessPoolExecutor(args.workers) as pool:
        for law,tau in SETTINGS:
            jobs=[(r,law,tau) for r in source]
            result=list(pool.map(simulate,jobs))
            records.extend(r for r,_ in result)
            for r,trace in result:
                if trace is not None:
                    paths[r["history"]+"_"+str(tau)]=trace
            for name in ("gradual","late"):
                rows=[r for r,_ in result if r["history"]==name]
                completed=[r for r in rows if r["alive"]]
                print("%.1f"%(time.monotonic()-t0),law,tau,name,len(completed),
                      *(sum(r.get(k,0) for r in rows) for k in ("split","sustained","gray","transfer_halved","passive_ok")),
                      *("%.3f"%np.median([r[k] for r in completed if k in r])
                        if any(k in r for r in completed) else "-"
                        for k in ("passive","error","transfer_living3","own_fixed3","own_living3")),
                      flush=True)
            write_csv(folder/"budget.csv",records)
    np.savez_compressed(folder/"budget_examples.npz",**paths)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--limit",type=int,default=100)
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--check-only",action="store_true")
    main(ap.parse_args())
