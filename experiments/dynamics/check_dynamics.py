"""Independent checks for the continuous orbit and moment identity."""
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

DATA=Path(__file__).parent/"data"


def rows(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))





def orbit():
    x=rows("continuous.csv")[0]
    with (DATA.parents[1]/"timing/data/gains.csv").open() as f:
        y=next(r for r in csv.DictReader(f) if r["seed"]==x["seed"])
    d,l,a,t=map(float,(y["dark"],y["light"],y["albedo"],y["temp"]))
    def eqn(_,v):
        p,T=v
        A=d+(l-d)*p
        w=np.maximum(0.,1.-.003265*(T+20.*(A-np.array([d,l]))-295.5)**2)
        recruits=w[1]*p/(w[1]*p+w[0]*(1.-p))
        return .1*(recruits-p),((917.*1.26*(1-A)/5.67e-8)**.25-T)/30.
    p=(a-d)/(l-d)
    def event(_,v):
        return v[0]-p
    event.direction=1
    sol=solve_ivp(eqn,[0.,2200.],[p,t+.01],events=event,method="LSODA",rtol=1.e-10,atol=1.e-11)
    ts=sol.t_events[0]
    temp=sol.y_events[0][:,1]
    assert sol.success and len(ts)>35
    assert np.max(abs(np.diff(ts[-6:])-float(x["period"])))<2.e-5
    assert abs(temp[-1]-t-float(x["delta"]))<2.e-5
    print("LSODA orbit",ts[-1]-ts[-2],"return temperature",temp[-1],flush=True)


def moments():
    source=np.random.default_rng(1288)
    for count in (2,3,7,500):
        for _ in range(100):
            a=source.uniform(.22,.88,count)
            p=source.dirichlet(np.ones(count))
            theta=source.uniform(-3.,3.)
            mean=p@a
            z=a-mean
            v=p@(z*z)
            m3=p@(z**3)
            w=1-.003265*(theta-20*z)**2
            assert np.all(w>0)
            da=(.9*p+.1*p*w/(p@w))@a-mean
            predicted=.1*.003265*(40*theta*v-400*m3)/(1-.003265*(theta**2+400*v))
            assert abs(da-predicted)<1.e-13
    print("Moment response, 400 distributions verified.",flush=True)


if __name__=="__main__":
    moments()
    orbit()
