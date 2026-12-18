"""Prove attraction and phase-dependent switching in a delayed fixed pair.

Decimal constants are exact. Every interval operation rounds outward on
an integer grid. Only the numbers written for display use floating point.
Run with no arguments to check the certificate in the Python standard library.
"""
from fractions import Fraction
from math import isqrt
from pathlib import Path
import argparse
import csv

if not __debug__:
    raise RuntimeError("Enable assertions to verify the certificate.")

U=10**480


class Box:
    __slots__=("lo","hi")

    def __init__(self,lo,hi):
        assert isinstance(lo,int) and isinstance(hi,int) and lo<=hi
        self.lo,self.hi=lo,hi

    def __add__(self,other):
        b=point(other)
        return Box(self.lo+b.lo,self.hi+b.hi)
    __radd__=__add__

    def __neg__(self):
        return Box(-self.hi,-self.lo)

    def __sub__(self,other):
        return self+(-point(other))

    def __rsub__(self,other):
        return point(other)+(-self)

    def __mul__(self,other):
        b=point(other)
        v=(self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi)
        return Box(min(v)//U,-((-max(v))//U))
    __rmul__=__mul__

    def __truediv__(self,other):
        b=point(other)
        assert b.lo>0
        ends=((u*U,v) for u in (self.lo,self.hi) for v in (b.lo,b.hi))
        quot=[divmod(num,den) for num,den in ends]
        return Box(min(q for q,r in quot),max(q+bool(r) for q,r in quot))

    def fourth_root(self):
        assert self.lo>0
        return Box(isqrt(isqrt(self.lo*U**3)),1+isqrt(isqrt(self.hi*U**3)))

    def norm(self):
        return max(abs(self.lo),abs(self.hi))

    def mid(self):
        return (self.lo+self.hi)/(2*U)


def point(q):
    if isinstance(q,Box):
        return q
    assert isinstance(q,(str,int))
    y=Fraction(q)*U
    assert y.denominator==1
    return Box(y.numerator,y.numerator)


d,l=point(".14728334725562722"),point(".9635615100117683")
s=l-d
K,Q,T0=point(".003265"),point(20),point("295.5")
S,sigma,L=point(917),point("0.0000000567"),point("1.26")
off,on=point(".9"),point(".1")
gray=1-sigma*T0*T0*T0*T0/(S*L)


def surface(p,light):
    A=d+s*p
    T=(S*light*(1-A)/sigma).fourth_root()
    return A,T


def equilibrium():
    """Equal weights when T + q(A-(d+l)/2) = T0.

    For a trial integer p*U, albedo is a/U**2. Compare the fourth
    powers after multiplying by positive denominators, with no rounding.
    """
    def positive(p):
        a=d.lo*U+s.lo*p
        h=T0.lo*U-20*(a-(d.lo+l.lo)*U//2)
        assert h>0
        return 917*L.lo*(U**2-a)*U**6>sigma.lo*h**4
    low,high=0,U
    assert positive(low) and not positive(high)
    while high-low>1:
        j=(low+high)//2
        if positive(j):
            low=j
        else:
            high=j
    x=Box(low,high)
    A,T=surface(x,L)
    equal=T+Q*(A-(d+l)/2)-T0
    assert equal.lo<=0<=equal.hi
    return x


def step(x,light=L,deriv=False):
    """The light argument is the irradiance two updates earlier."""
    p,previous,old=x
    assert 0<p.lo and p.hi<U
    A,T=surface(old,light)
    slope=s*(Q-T/(4*(1-A)))
    def weight(shade):
        err=T-T0+Q*(A-shade)
        raw=1-K*err*err
        if raw.hi<=0:
            return point(0),point(0)
        if deriv:
            assert raw.lo>0, "Derivative crosses a cutoff"
        return Box(max(0,raw.lo),raw.hi),-2*K*err*slope
    wd,dd=weight(d)
    wl,dl=weight(l)
    b=(1-p)*wd+p*wl
    assert b.lo>U//1000
    new=off*p+on*p*wl/b
    if not deriv:
        return (new,p,previous)
    a=off+on*wl*wd/(b*b)
    h=on*p*(1-p)*(dl*wd-dd*wl)/(b*b)
    m=off+on*weight(gray)[0]/b
    return (new,p,previous),a,h,m,b


def certify(center,radius,n,cycle):
    """Enclose the return map and its derivative on an entire cube."""
    x=tuple(Box(y.lo-radius,y.hi+radius) for y in center)
    assert all(y.lo==y.hi for y in center)
    z=center
    J=[[point(int(i==j)) for j in range(3)] for i in range(3)]
    product=point(1)
    phases=[]
    for i in range(n):
        if i and cycle:
            assert (x[0]-center[0]).lo>radius or (x[0]-center[0]).hi<-radius
        A,T=surface(x[0],L)
        future,a,h,m,b=step(x,deriv=True)
        phases.append(dict(phase=i,p_low=x[0].lo/U,p_high=x[0].hi/U,
                           temperature_low=T.lo/U,temperature_high=T.hi/U,
                           min_weight=b.lo/U))
        J=[[a*u+h*v for u,v in zip(J[0],J[2])],J[0],J[1]]
        product*=m
        x=future
        z=step(z)
    norm=max(sum(y.norm() for y in row) for row in J)
    residual=max((u-v).norm() for u,v in zip(z,center))
    assert norm<U and residual*U+norm*radius<radius*U,(norm/U,residual/U,radius/U)
    if cycle:
        assert product.lo>U
    print(n,"steps, norm <=",norm/U,"center displacement <=",residual/U,
          "gray factor",product.lo/U,product.hi/U)
    return phases


def reaches(initial,pulses,center,radius,steps,match=None):
    """Enclose the transient through entry into the designated cube.

    When matching histories, set the current light fraction before reading
    the temperature. Keep the two previous environmental readings intact.
    """
    x=initial
    for t in range(steps):
        if t==match:
            x=(point(".5588"),*x[1:])
            previous=surface(x[1],L)[1]
            current=surface(x[0],L)[1]
            assert (previous.hi<current.lo if t==201 else current.hi<previous.lo)
        x=step(x,L*point(pulses.get(t-2,1)))
    assert steps>max(pulses)+2
    distance=max((u-v).norm() for u,v in zip(x,center))
    print("Pulses",pulses,"match",match,"time",steps,"distance <=",distance/U)
    assert distance<radius


def narrow_orbit(center,radius):
    """Enclose the same periodic point tightly enough to follow a pulse.

    Rounded iteration supplies a candidate only. The contraction test is
    repeated on the smaller cube, which lies inside the original one.
    """
    x=center
    for _ in range(7500):
        y=step(x)
        x=tuple(point_on_grid(z) for z in y)
    r=U//10**180
    assert max((u-v).norm() for u,v in zip(x,center))+r<radius
    certify(x,r,10,True)
    return tuple(Box(u.lo-r,u.hi+r) for u in x)


def point_on_grid(z):
    mid=(z.lo+z.hi)//2
    return Box(mid,mid)


def main(out):
    pe=equilibrium()
    rest=(Box(pe.lo,pe.lo),)*3
    orbit=tuple(map(point,(".6209494947006464",".656125736679206",".6594035924662436")))
    radius=U//10**10
    assert pe.hi-pe.lo<radius
    certify(rest,radius,16,False)
    phases=certify(orbit,radius,10,True)
    start=(pe,)*3
    reaches(start,{0:".92"},rest,radius,500)
    reaches(start,{0:".88"},orbit,radius,400)
    # Check all ten pulse dates, both during the approach to the orbit
    # and on the limiting orbit itself. End on phase zero for the cycle.
    limit=narrow_orbit(orbit,radius)
    times=[500,500,511,460,440,440,518,509,200,200]
    for j,n in enumerate(times):
        target=rest if j in (3,4,5) else orbit
        reaches(start,{0:".88",200+j:".88"},target,radius,200+n)
        reaches(limit,{j:".88"},target,radius,n)
    # Equal present composition and light. The two past samples differ.
    for t in (201,205):
        reaches(start,{0:".88"},orbit,radius,460,match=t)
        target=orbit if t==201 else rest
        reaches(start,{0:".88",t:".88"},target,radius,600 if t==201 else 524,match=t)
    if out:
        with out.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=phases[0],lineterminator="\n")
            w.writeheader()
            w.writerows(phases)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path)
    main(ap.parse_args().out)
