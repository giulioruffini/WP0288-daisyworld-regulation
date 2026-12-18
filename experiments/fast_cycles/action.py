"""Hold irradiance fixed and intervene on the albedo produced by one replacement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from residual import HERE,S
from residual import (SIG,TOPT,L0,D,N,YEARS,OPT,RES,SETTINGS,update,seeds,get_start,write)
from switch import K,Q


def temp(L,A):
    assert 0.<=A<1.
    return (S*L*(1.-A)/SIG)**.25


def pulse(v,seed,where):
    a=v.copy()
    rng=np.random.default_rng([288,seed,52088])
    for j in range(10):
        assert update(a,L0,rng,False) is not None
    A=a.mean()
    records=[]
    for amp in [.03,.06,.09,.12,.15]:
        for sign in (-1,1):
            L=L0*(1.+sign*amp)
            hold=temp(L,A)
            target=1.-SIG*TOPT**4/(S*L)
            x=a.copy()
            wt=np.maximum(0.,1.-K*(hold-TOPT+Q*(A-a))**2)
            observed=update(x,L,np.random.default_rng([288,seed,52089]),False)
            control=temp(L0,OPT)
            assert abs(control-TOPT)<1.e-10
            row=dict(seed=seed,condition=where,amp=amp,sign=sign,L=L,A=A,sd=a.std(),
                     error0=hold-TOPT,request=target-A,valid=int(observed is not None),
                     common_up=temp(L0,OPT+.01)-control,common_down=temp(L0,OPT-.01)-control)
            if observed is not None:
                assert abs(hold-observed)<1.e-10
                expected=D/N*(np.sum(wt*a)/wt.sum()-A)
                delta=x.mean()-A
                living=temp(L,A+delta)
                reverse=temp(L,A-delta)
                assert abs(living-hold*(1.-delta/(1.-A))**.25)<1.e-9
                row.update(expected=expected,delta=delta,expected_ratio=expected/(target-A),
                           ratio=delta/(target-A),same_sign=int(delta*(target-A)>0),
                           better=int(abs(living-TOPT)<abs(hold-TOPT)),
                           reversed_worse=int(abs(reverse-TOPT)>abs(hold-TOPT)),
                           error1=living-TOPT,opposite=reverse-TOPT)
            records.append(row)
    return records


def one(seed):
    a=get_start((30,seed))[1]
    result=pulse(a,seed,"training")
    for mode in ("flat","year","decade"):
        b=a.copy()
        annual,decade,tau=SETTINGS[mode]
        hist=np.zeros((1+YEARS//10,30)); s=np.zeros((len(hist),4))
        profile=np.zeros((10*D,3)); record=np.zeros(3)
        assert RES(b,seed,annual,decade,tau,0.,YEARS,hist,s,profile,record)==0
        result.extend(pulse(b,seed,mode))
    return result


def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(5) as pool:
        rows=[r for block in pool.map(one,sorted(seeds(30))) for r in block]
    data=pd.DataFrame(rows)
    assert len(data)==83*4*10
    write(folder,"actions",rows)
    x=pd.read_csv(HERE/'data/intact.csv').query("time>=1380").set_index(['condition','seed'])
    summary=[]
    for (mode,amp),d in data.groupby(['condition','amp']):
        both=(d.groupby("seed").valid.sum()==2)
        r=d[d.seed.isin(both[both].index)]
        s=dict(condition=mode,amp=amp,n=int(both.sum()),tests=len(d),valid=d.valid.sum(),
               correct=d.same_sign.sum(),better=d.better.sum(),worse=d.reversed_worse.sum(),
               expected=d.expected_ratio.median(),observed=d.ratio.median())
        for col in ['opposite','error0','error1']:
            err=np.sqrt((r.set_index("seed")[col]**2).groupby("seed").mean())
            s[col]=err.median()
            if col!="opposite" and amp==.12:
                target=x.loc[mode,col].reindex(err.index)
                assert np.allclose(target,err,rtol=0.,atol=1.e-9)
        summary.append(s)
    write(folder,"action_summary",summary)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print("Fixed intervention",data.common_down.min(),data.common_up.max())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    opt=ap.parse_args()
    main(opt.folder)
