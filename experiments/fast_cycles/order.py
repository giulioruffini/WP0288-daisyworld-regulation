"""Classical area equations, original and extended thermal laws and full-cover pair."""
import argparse
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq,root
from residual import S,SIG,TOPT,write
from pairs import pairs,increments,radiation,K,Q,L0

HALF=.25
BASE=.50
MORT=.30
SHADE=np.array([.25,.75])
LIGHT=1.15
def calc(y,L,eps=0.,tau=0.,fourth=False):
    bare=1.-sum(y[:2])
    A=BASE+np.dot(SHADE-BASE,y[:2])
    T=y[2] if tau else radiation(A,L)
    patch=(T**4+4*TOPT**3*Q*(A-SHADE))**.25 if fourth else T+Q*(A-SHADE)
    fitness=np.maximum(0.,1.-K*(patch-TOPT)**2)
    rate=y[:2]*(bare*fitness-MORT)+eps*bare
    return np.r_[rate,(radiation(A,L)-T)/tau] if tau else rate

def jac(fn,x):
    return np.column_stack([(fn(x+v)-fn(x-v))/(2.*w) for v,w in zip(
        np.diag(np.maximum(1.,np.abs(x))*2e-6),np.maximum(1.,np.abs(x))*2e-6)])

def spectrum(L,eps,tau,fourth=False):
    fn=lambda y:calc(y,L,eps,tau,fourth)
    start=np.array([.135,.535,294.][:3 if tau else 2])
    fp=root(fn,start,tol=1.e-12).x
    assert min(fp)>0. and sum(fp[:2])<1. and max(abs(fn(fp)))<2.e-10
    A=BASE+HALF*(fp[1]-fp[0])
    J=jac(fn,fp)
    if not eps and not tau and not fourth:
        b=1-K*(HALF*Q)**2
        B=2*K*HALF*Q*(radiation(A,L)/(4*(1-A))-Q)
        d=HALF*B*MORT/b
        exact=np.diag(fp)@np.array([[-b-d,-b+d],[-b+d,-b-d]])
        assert np.allclose(exact,J,atol=2.e-8,rtol=0.)
    r=np.linalg.eigvals(J)
    v=sorted(r,key=lambda w:(w.real,w.imag),reverse=True)
    return dict(light=L,seed=eps,thermal=tau,fourth=int(fourth),dark=fp[0],light_cover=fp[1],A=A,
                temp=radiation(A,L),re1=v[0].real,im1=v[0].imag,re2=v[1].real,im2=v[1].imag,
                re3=v[2].real if tau else None,im3=v[2].imag if tau else None)

def continuous(row,tau,law,step):
    c=row["c"];chi=row["chi"];d=row["dark"];l=row["light"]
    Ae=row["albedo"];Te=row["temp"]
    def rhs(t,x):
        a,b=x
        target=radiation(a,L0)
        temp_rate=(target-b)/tau if law=="relax" else (S*L0*(1.-a)/SIG-b**4)/(4*Te**3*tau)
        return increments(a,b,d,l)[0],temp_rate
    J=np.array([[chi*Q,chi],[-c/tau,-1./tau]])
    assert np.allclose(jac(lambda x:np.asarray(rhs(0,x)),np.array([Ae,Te])),J,atol=2e-8,rtol=0)
    ev=max(np.linalg.eigvals(J),key=lambda z:z.imag)
    def cross(t,x):
        return x[0]-Ae
    cross.direction=1
    t=np.arange(0.,1400.01,.1)
    result=solve_ivp(rhs,[0.,1400.],(Ae+.02,Te),method="DOP853",t_eval=t,events=cross,
                     rtol=2.e-11,atol=1.e-12,max_step=step)
    assert result.success
    A,T=result.y
    final=t>1100.
    periods=np.diff(result.t_events[0])
    span=T[final].ptp() if hasattr(T,'ptp') else np.ptp(T[final])
    period=None
    if span>1.:
        period=np.mean(periods[-5:])
        assert np.ptp(periods[-5:])<1.e-6
    w=[increments(x,y,d,l)[1] for x,y in zip(A,T)]
    row=dict(law=law,thermal=tau,max_step=step,crit=1./(Q*chi),sigma=ev.real,omega=ev.imag,
             min_weight=min(w),T_low=T[final].min(),T_high=T[final].max(),period=period)
    return row,np.stack((t,A,T))

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    table=[]
    for eps in (0.,.001):
        taucrit=brentq(lambda t:spectrum(LIGHT,eps,t)['re1'],20.,90.)
        for t in (0.,1.,taucrit,65.):
            table.append(spectrum(LIGHT,eps,t))
    table.append(spectrum(LIGHT,0.,0.,True))
    for row in table:
        print(*(round(v,5) for v in row.values() if v is not None))
    write(folder,"classical",table)
    details={};out=[]
    for law in ("relax","power"):
        for tau in (1.,12.,30.):
            for step in (.5,.25):
                r,z=continuous(pairs()[0],tau,law,step)
                out.append(r)
                if step==.25:
                    details[law+str(int(tau))]=z
                    print(law,tau,r['period'],r['T_low'],r['T_high'],r['sigma'],r['omega'])
    write(folder,"heat",out)
    np.savez_compressed(folder/"thermal_paths.npz",**details)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
