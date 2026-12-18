"""Nonlinear response of two inherited shades at constant irradiance."""
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import brentq

from pairs import pairs, Q, L0, K, S, SIG, TOPT, R, radiation
from switch import OPT
from aggregate import write
from switch_period import HERE
from evolving_lag import spectrum


def make(d,l,label):
    ae=brentq(lambda A:radiation(A)-TOPT+Q*(A-(d+l)/2),d,l,xtol=1.e-14)
    T=radiation(ae)
    pe=(ae-d)/(l-d)
    c=T/(4*(1-ae))
    chi=2*R*K*Q*(ae-d)*(l-ae)/(1-K*(Q*(l-d)/2)**2)
    return dict(seed=label,dark=d,light=l,ae=ae,pe=pe,te=T,
                g=chi*(c-Q),critical=1+1/(Q*chi))


def cases():
    out=[]
    anchors=[make(.25,.98,0)]
    for row in pairs():
        base=make(row["dark"],row["light"],int(row["seed"]))
        assert abs(base["ae"]-row["albedo"])<1.e-10
        assert abs(base["g"]-(1-row["b"]))<1.e-10
        anchors.append(base)
    for base in anchors:
        q=base["critical"]
        for D in range(5):
            for kick in (.002,.05):
                out.append(dict(**base,delay=D,tau=1.,kick=kick,arm="delayed"))
        for tau,arm in [(q*.96,"below"),(30.,"above")]+([(24.,"example")] if base["seed"]==0 else []):
            for kick in (.002,.05,.2):
                out.append(dict(**base,delay=0,tau=tau,kick=kick,arm=arm))
    return out


def series(configs,n,window=4096):
    def col(k):
        return np.array([b[k] for b in configs])
    d,l,ae,te,pe,kick,tau,D=map(col,("dark","light","ae","te","pe","kick","tau","delay"))
    s=l-d
    A=ae+s*kick
    T=np.where(tau==1.,radiation(A),te)
    assert np.all((d<A)&(A<l))
    m=len(A)
    offset=np.broadcast_to(T+Q*A,(D.max()+1,m)).copy()
    tail=np.empty((m,window))
    earlier=np.empty((m,window))
    good=np.ones(m,dtype=bool)
    worst=np.full(m,np.inf)
    stop=np.full(m,n)
    idx=np.arange(m)
    held=np.zeros(m,dtype=int)
    gray_log=np.zeros(m)
    dark_log=np.zeros(m)
    light_log=np.zeros(m)
    for t in range(n):
        offset[t%len(offset)]=T+Q*A
        p=(A-d)/s
        signal=offset[(t-D)%len(offset),idx]
        wd=np.maximum(0.,1.-K*(signal-Q*d-TOPT)**2)
        wl=np.maximum(0.,1.-K*(signal-Q*l-TOPT)**2)
        b=(1-p)*wd+p*wl
        fail=b<1.e-9/8000
        stop[good&fail]=t
        good&=~fail
        held+=fail
        worst=np.minimum(worst,b)
        if t>=n-window:
            tail[:,t-(n-window)]=T
            for z,logs in [(OPT,gray_log),(d+.01,dark_log),(l-.01,light_log)]:
                w=np.maximum(0.,1.-K*(signal-Q*z-TOPT)**2)
                logs+=np.log(1.-R+R*w/np.where(fail,1.,b))
        if n-window*2<=t<n-window:
            earlier[:,t-(n-2*window)]=T
        # Continue a shadow copy through any gap to diagnose the effect of
        # suspending replacement. After the first gap, the strict run has ended.
        birth=np.where(fail,p,p*wl/np.where(fail,1.,b))
        A=(1.-R)*A+R*(d+s*birth)
        T=T+(radiation(A)-T)/tau
    records=[]
    for j,c in enumerate(configs):
        D=c["delay"]
        linear=(c["g"]<2*np.sin(np.pi/(4*D+2))) if c["arm"]=="delayed" else c["tau"]<c["critical"]
        r=dict(**c,stable=int(linear),completed=int(good[j]),steps=stop[j],missed=held[j],
               min_weight=worst[j],held_sd=tail[j].std())
        if good[j]:
            y=tail[j]
            signs=y>y.mean()
            up=np.flatnonzero(~signs[:-1]&signs[1:])
            period=np.mean(np.diff(up)) if len(up)>3 and y.std()>.01 else None
            _,power=spectrum(y)
            r.update(sd=y.std(),rms=np.sqrt(np.mean((y-c["te"])**2)),
                     previous_sd=earlier[j].std(),period=period,power=power,
                     cold=y.min(),hot=y.max(),rare_gray=gray_log[j]/window,
                     inward_dark=dark_log[j]/window,inward_light=light_log[j]/window)
        records.append(r)
    return records


def run(folder):
    folder.mkdir(exist_ok=True,parents=True)
    records=series(cases(),20000)
    write(folder/"delay_pairs.csv",records)
    import pandas as pd
    x=pd.DataFrame(records)
    x["large"]=x.sd>1.
    x["damped"]=x.sd<.001
    print(x.loc[x.seed>0].groupby(["arm","delay","kick"])[["stable","completed","damped","large"]].sum())
    print(x.loc[(x.seed==0)&(x.arm.isin(["delayed","example"])),["arm","delay","kick","stable","completed","missed","rms","period"]])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=HERE/"data")
    run(ap.parse_args().out)
