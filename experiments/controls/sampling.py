"""Separate changes in the light measurement from changes in the birth schedule."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import ctypes as ct
import subprocess
import time
import tempfile
import numpy as np
from replay import HERE,sw,starting,evaluate,digest,STEPS
from heat_budget import replacement

AMP=.28
N=sw.N
PERIODS=(4,5,10)
V=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
F=ct.c_double;I=ct.c_int


def setup(path):
    global C
    C=ct.CDLL(path)
    C.integrate_weights.argtypes=[V,F,I,V,V,V]
    C.integrate_weights.restype=None
    C.events.argtypes=[V,I,F,I,F,I,V,V]
    C.events.restype=I


def nodes(period,n):
    x,w=np.polynomial.legendre.leggauss(n)
    light=sw.L0+AMP*np.sin(2*np.pi*(np.arange(period)[:,None]+.5*(1+x))/period)
    return light,w/2


def check():
    rng=np.random.default_rng(1288)
    for n in (8,32):
        for p in PERIODS:
            light,w=nodes(p,n)
            for L in light:
                x=rng.random(N)
                A=x.mean()
                integrated=np.empty(N)
                C.integrate_weights(x,A,n,L,w,integrated)
                T=(sw.S*(1-A)*L/sw.SIG)**.25
                W=np.maximum(0.,1-sw.K*(T[:,None]+sw.Q*(A-x)-sw.TOPT)**2)
                np.testing.assert_allclose(integrated,w@W,atol=2.e-13,rtol=0.)


def one(job):
    p,seed=job
    out=[]
    for rule in ("one","mean8","mean32","events"):
        a,levels,rng=starting(seed,"full",period=p,amplitude=AMP,noisy=False)
        if rule=="events":
            opportunities=sw.D*STEPS
            profile=np.zeros((p*sw.D,2))
            info=np.zeros(2)
            missed=C.events(a,seed,AMP,p*sw.D,0.,STEPS,profile,info)
            assert missed>=0
        else:
            opportunities=STEPS
            missed=0
            if rule!="one":
                n=int(rule[4:])
                light,w=nodes(p,n)
                weights=np.empty(N)
            for i,L in enumerate(levels):
                if rule=="one":
                    ok=sw.update(a,L,rng,True) is not None
                else:
                    A=a.mean()
                    C.integrate_weights(a,A,n,light[i%p],w,weights)
                    ok=replacement(a,A,None,rng,True,weights)
                if not ok:missed+=1
        out.append(dict(period=p,rule=rule,seed=seed,opportunities=opportunities,
                        missed=missed,strict=int(missed==0),sha256=digest(a),
                        **evaluate(a,seed)))
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    if args.destination.exists():raise FileExistsError(args.destination)
    with tempfile.TemporaryDirectory() as d:
        path=str(Path(d)/"weights.so")
        subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                        str(HERE/"quadrature.cpp"),"-o",path],check=True)
        setup(path)
        check()
        print("All 38 sets of averaged weights agree with direct quadrature.",flush=True)
        with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(path,)) as pool:
            jobs=[(p,seed) for seed in range(7,47) for p in PERIODS]
            out=[]
            t=time.monotonic()
            for i,r in enumerate(pool.map(one,jobs),1):
                out.extend(r)
                if i==1 or i%12==0:
                    print(i,len(out),round(time.monotonic()-t,1),"s",flush=True)
        sw.write_csv(args.destination,out)
