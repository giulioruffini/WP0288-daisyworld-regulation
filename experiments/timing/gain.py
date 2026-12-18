"""Local frequency response of a two-shade approximation. Derived after the probes."""
import argparse
import cmath
import csv
import math
from pathlib import Path
import numpy as np
from hold import starting_pairs
from switch import K, L0, Q, SIG, S, TOPT, write_csv
from rhythms import PERIODS

R = 0.1


def temp(a, level):
    return (S*level*(1-a)/SIG)**.25


def map_one(a, level, d, l):
    p = (a-d)/(l-d)
    t = temp(a,level)
    wd,wl = [max(0.,1.-K*(t+Q*(a-shade)-TOPT)**2) for shade in (d,l)]
    recruits = p*wl/(p*wl+(1-p)*wd)
    return a+R*(l-d)*(recruits-p)


def equilibrium(d,l):
    lo, hi = d,l
    def balance(x):
        return temp(x,L0) + Q*(x-(l+d)/2) - TOPT
    assert balance(lo)>0>balance(hi)
    for _ in range(75):
        mid = (lo+hi)/2
        if balance(mid)>0:
            lo = mid
        else:
            hi = mid
    assert abs(balance(mid))<1e-10
    return mid


def result(seed, a):
    d,l = float(a[a<.5].mean()), float(a[a>=.5].mean())
    eq = equilibrium(d,l)
    t = temp(eq,L0)
    w = 1-K*(Q*(l-d)/2)**2
    assert d<eq<l and w>0
    chi = 2*R*K*Q*(eq-d)*(l-eq)/w
    c = t/(4*(1-eq))
    b = 1-chi*(c-Q)
    threshold = chi*(c-2*Q)
    assert abs(b)<1 and 0<threshold<4
    crossover = math.pi/math.asin(math.sqrt(threshold)/2)
    assert abs(map_one(eq,L0,d,l)-eq)<1e-12
    h = 1.e-6
    numerical_b=(map_one(eq+h,L0,d,l)-map_one(eq-h,L0,d,l))/(2*h)
    numerical_chi=(map_one(eq,L0+h,d,l)-map_one(eq,L0-h,d,l))/(2*h)/(t/(4*L0))
    assert abs(numerical_b-b)<1.e-7 and abs(numerical_chi-chi)<1.e-8
    datum=dict(seed=seed,dark=d,light=l,albedo=eq,temp=t,chi=chi,c=c,b=b,period=crossover)
    for p in PERIODS:
        z = cmath.exp(2j*math.pi/p)
        gain=abs(1-c*chi/(z-b))
        assert (gain<1)==(p>crossover)
        # Drive the actual deterministic scalar recurrence at a vanishingly small amplitude.
        wave=np.sin(2*np.pi*np.arange(4*p)/p)
        L=L0*(1+1e-6*wave)
        state=eq
        observed=[]
        for level in L:
            observed.append(temp(state,level)-t)
            state=map_one(state,level,d,l)
        ratio=np.linalg.norm(observed[-p:])/np.linalg.norm(temp(eq,L[-p:])-t)
        assert abs(ratio-gain)<1e-4,(seed,p,ratio,gain)
        datum["g"+str(p)] = gain
    return datum


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows=[result(seed,x) for seed,(x,_,_) in starting_pairs().items()]
    write_csv(args.out,rows)
    for key in ("period","chi","c","b","g8","g10","g30","g240"):
        print(key, np.percentile([r[key] for r in rows],[0,50,100]))


if __name__=="__main__":
    assert __debug__
    main()
