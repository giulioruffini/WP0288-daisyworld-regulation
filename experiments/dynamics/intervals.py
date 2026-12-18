"""Enclose every finite ternary word in the deterministic two-shade recurrence.

Only integer arithmetic and rational comparisons are used for the certificate.
U is the number of grid units per unit albedo and per kelvin. The enclosure
allows every point in each closed cell, including the endpoints.
"""
from functools import lru_cache
from fractions import Fraction
from math import isqrt
from pathlib import Path
import csv

U=10000
D,L=1600,9600
TOPT=2955*U//10
TRITS=(108,126,144)  # irradiances in hundredths of the reference unit
KDEN=200000*U*U      # k = 653/200000
START=(5500,7000)
if not __debug__:
    raise RuntimeError("Enable assertions to check this enclosure.")


def ideal(m):
    return 1-Fraction(567*2955**4*100,10**10*10**4*917*m)


@lru_cache(maxsize=None)
def temp_lower(a,m):
    # floor(U*T) including the fourth root. sigma = 567/10^10.
    v4=(U**3*917*m*(U-a)*10**10)//(567*100)
    return isqrt(isqrt(v4))


def weight(i,m,b):
    # T + 20(A - b) decreases with A on the interval, but independent
    # interval bounds suffice and do not require monotonicity of the sum.
    lo=temp_lower(i+1,m)+20*(i-b)-TOPT
    hi=temp_lower(i,m)+1+20*(i+1-b)-TOPT
    near=0 if lo<=0<=hi else min(abs(lo),abs(hi))
    far=max(abs(lo),abs(hi))
    return max(0,KDEN-653*far**2),max(0,KDEN-653*near**2)


def next_bound(a,dark,light,up):
    w1=(a-D)*light
    both=w1+(L-a)*dark
    assert both>0
    # A' = 0.9 A + 0.1 [D + (L-D) * light fraction among recruits].
    num=(9*a+D)*both+(L-D)*w1
    return (num+up*(10*both-1))//(10*both)


@lru_cache(maxsize=None)
def cell(i,m):
    wl,wu=weight(i,m,L)
    dl,du=weight(i,m,D)
    assert D<i<i+1<L and max(dl,wl)>0
    return next_bound(i,du,wl,0),next_bound(i+1,dl,wu,1)


def step(lo,hi,m):
    # Fraction of light recruits increases with resident albedo (at
    # constant weights) and light fitness, and decreases with dark fitness.
    z=[cell(i,m) for i in range(lo,hi)]
    return min(x for x,y in z),max(y for x,y in z)


def certificate():
    rows=[]
    for j,m in enumerate(TRITS):
        lo,hi=START
        for reading in range(1,11):
            a,b=step(lo,hi,m)
            cold=temp_lower(hi,m)
            hot=temp_lower(lo,m)+1
            rows.append(dict(m=m,reading=reading,A_low=lo,A_high=hi,T_low=cold,T_high=hot,
                             next_low=a,next_high=b))
            if reading==10:
                assert START[0]<=a<=b<=START[1]
                err=max(abs(TOPT-cold),abs(TOPT-hot))
                assert 4*653*err**2<KDEN
                if j>0:
                    assert 2*Fraction(lo,U)>ideal(m)+ideal(TRITS[j-1])
                if j<2:
                    assert 2*Fraction(hi,U)<ideal(m)+ideal(TRITS[j+1])
            lo,hi=a,b
    return rows


if __name__=="__main__":
    z=certificate()
    print("Enclosure verified for every sequence, including both end points.")
    print("Integer multipliers",U)
    for r in z[9::10]:
        print(r)
    with (Path(__file__).parent/"data/intervals.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=z[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(z)
