"""Frequency response and autonomous motion in measured two-shade reductions."""
import math
from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from switch_period import HERE
from switch import K, Q, L0, S, SIG, TOPT, write_csv
from evolving_lag import spectrum

GAINS = HERE.parent/"timing/data/gains.csv"
R=.1


def pairs():
    with GAINS.open() as f:
        return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]


def radiation(a, level=L0):
    return (S*level*(1-a)/SIG)**.25


def increments(a,t,d,l):
    p=(a-d)/(l-d)
    wd=max(0.,1.-K*(t-TOPT+Q*(a-d))**2)
    wl=max(0.,1.-K*(t-TOPT+Q*(a-l))**2)
    mean=(1-p)*wd+p*wl
    if mean<1.e-12:
        raise ArithmeticError("No viable parents")
    return R*(l-d)*p*(1-p)*(wl-wd)/mean,mean


def transfer(period,tau,datum):
    z=np.exp(2j*np.pi/period)
    chi,c=datum["chi"],datum["c"]
    h=1+chi*Q
    j=1-1/tau
    denom=tau*(z-h)*(z-j)+z*c*chi
    return chi*z/denom, z*(z-h)/denom, z/(tau*(z-j))


def matrix(tau,row):
    h=1+Q*row["chi"]
    k=row["c"]/tau
    return np.array([[h,row["chi"]],[-k*h,1.-1./tau-k*row["chi"]]])


def response(row,tau,start=.01,period=0,steps=6000,drive=0.,shift=0.):
    d,l=row["dark"],row["light"]
    a,t=row["albedo"],row["temp"]+start
    if shift:
        a+=shift
        t=radiation(a)
    z=np.empty((steps,3))
    for j in range(steps):
        inc,w=increments(a,t,d,l)
        z[j]=a,t,w
        a+=inc
        level=L0*(1.+drive*math.sin(2*math.pi*(j+1)/period)) if period else L0
        t+=(radiation(a,level)-t)/tau
    return z


def discrete(row,tau):
    seed=int(row["seed"])
    h=1+row["chi"]*Q
    crit=h/(h-1)
    w=max(np.linalg.eigvals(matrix(tau,row)),key=abs)
    assert (abs(w)<1)==(tau<crit)
    assert abs(np.linalg.det(matrix(tau,row))-h*(1-1/tau))<1.e-12
    center=row["albedo"],row["temp"]
    d,l=row["dark"],row["light"]
    def step(v):
        a,t=v
        a+=increments(a,t,d,l)[0]
        return np.array([a,t+(radiation(a)-t)/tau])
    deriv=np.array([(step(center+u)-step(center-u))/2.e-6 for u in 1.e-6*np.eye(2)]).T
    assert np.allclose(deriv,matrix(tau,row),rtol=1.e-5,atol=5.e-8)
    report=dict(seed=seed,tau=tau,critical=crit,radius=abs(w),
                period_linear=2*np.pi/np.angle(w) if np.angle(w)>0 else None)
    if tau in (1,12):
        if tau==1:
            test=np.geomspace(2,1.e5,500)
            a,t,_=transfer(test,1,row)
            assert np.all(np.diff(abs(t))<0) and np.all(np.diff(abs(a))>0)
            assert np.max(abs(a-row["chi"]/(np.exp(2j*np.pi/test)-row["b"])))<1.e-12
        else:
            peak=minimize_scalar(lambda p:-abs(transfer(p,tau,row)[1]),bounds=(2,200),method="bounded")
            assert 5<peak.x<150
            report.update(peak_period=peak.x,peak_T=-peak.fun)
        p=round(report.get("peak_period",30))
        a,t,_=transfer(p,tau,row)
        z=response(row,tau,start=0,period=p,steps=100*p,drive=1.e-7)
        scale=1.e-7*row["temp"]/4
        harmonic=2j*np.exp(-2j*np.pi*np.arange(p)/p)
        measured=harmonic@(z[-p:,:2]-center)/(p*scale)
        assert np.allclose(measured,[a,t],rtol=1.e-5,atol=1.e-8)
    series=response(row,tau)
    late=series[-2400:]
    per,power=spectrum(late[:,1])
    report.update(period_observed=per if per else None,power=power,minA=late[:,0].min(),
                  maxA=late[:,0].max(),minT=late[:,1].min(),maxT=late[:,1].max(),
                  sdT=late[:,1].std(),min_fitness=late[:,2].min())
    return report,series


def continuous(row,tau=30):
    """Fixed point of the return map on A=Ae with positive velocity."""
    d,l=row["dark"],row["light"]
    a0,t0=row["albedo"],row["temp"]
    def rhs(t,state):
        a,T=state
        return increments(a,T,d,l)[0],(radiation(a)-T)/tau
    def section(t,state):
        return state[0]-a0
    section.direction=1
    # Start on the section. The second crossing is the first return.
    section.terminal=2
    def crossing(delta,max_step=.15):
        sol=solve_ivp(rhs,[0,180],[a0,t0+delta],method="DOP853",events=section,
                      rtol=2.e-11,atol=1.e-12,dense_output=True,max_step=max_step)
        assert len(sol.t_events[0])==2 and sol.success
        return sol.y_events[0][1,1]-t0,sol
    assert row["chi"]*Q>1/tau
    value=brentq(lambda x:crossing(x)[0]-x,.1,17,xtol=1.e-9)
    final,sol=crossing(value,.05)
    assert abs(value-final)<1.e-6
    period=sol.t[-1]
    eps=.001
    multiplier=(crossing(value+eps)[0]-crossing(value-eps)[0])/(2*eps)
    assert abs(multiplier)<1.
    times=np.linspace(0,period,2001)
    a,t=sol.sol(times)
    weight=min(increments(x,z,d,l)[1] for x,z in zip(a,t))
    assert weight>.01 and a.min()>d and a.max()<l
    return dict(seed=int(row["seed"]),tau=tau,critical=1/(Q*row["chi"]),delta=value,
                residual=abs(value-final),period=period,multiplier=multiplier,minA=a.min(),
                maxA=a.max(),minT=t.min(),maxT=t.max(),min_fitness=weight)


def run(path):
    path.mkdir(exist_ok=True,parents=True)
    data=pairs()
    trial=data[0]
    assert int(trial["seed"])==7
    cont=continuous(trial)
    print("Shooting",cont,flush=True)
    write_csv(path/"continuous.csv",[cont])
    rows=[]
    for tau in (1,12,20,30,60):
        for row in data:
            stat,trace=discrete(row,tau)
            rows.append(stat)
        subset=[r for r in rows if r["tau"]==tau]
        print(tau,sum(r["radius"]>1 for r in subset),sum(r["sdT"]>1 for r in subset),subset[0],flush=True)
    write_csv(path/"pairs.csv",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=HERE/"data")
    run(ap.parse_args().out)
