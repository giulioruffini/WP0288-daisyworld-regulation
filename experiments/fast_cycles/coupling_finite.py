"""Individual histories in the test of different gains between albedo and climate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from residual import HERE,OPT,D,N,L0,TOPT,S,SIG
from switch import K,Q,MUT,update


def advance(a,rho,L,rng,mutate):
    A=a.mean()
    T=(S*L*((1.-OPT)-rho*(A-OPT))/SIG)**.25 if rho!=1. else (S*L*(1.-A)/SIG)**.25
    wt=np.maximum(0.,1.-K*(T+Q*(A-a)-TOPT)**2)
    if wt.sum()<1.e-9: return None
    gone=rng.choice(N,D,replace=False)
    who=rng.choice(N,D,p=wt/wt.sum())
    z=rng.normal(0,MUT,D)
    a[gone]=np.clip(a[who]+z,0.,1.) if mutate else a[who]
    return T


def run(settings):
    seed,amp,home=settings
    rng=np.random.default_rng(seed)
    a=np.full(N,OPT)
    failed=None
    for j in range(1390):
        L=L0+amp*min(1.,j/840.)*np.sin(2*np.pi*(j%30)/30) if j<1380 else L0
        check=home==1. and (j in (0,700,1379,1389))
        if check:
            other=np.random.default_rng(seed)
            other.bit_generator.state=rng.bit_generator.state
            mirror=a.copy()
            control=update(mirror,L,other,j<1380)
        t=advance(a,home,L,rng,j<1380)
        if check:
            assert control==t and np.array_equal(a,mirror)
        if t is None:
            failed=j
            break
    out=[]
    for test in (.70,1.):
        row=dict(seed=seed,amp=amp,home=home,test=test,failed=failed)
        if failed is None:
            row.update(mean=a.mean(),sd=a.std())
            out2=[]
            for sign in (-1,1):
                x=a.copy()
                rng2=np.random.default_rng([288,seed,730512])
                L=L0*(1.+sign*.12)
                for j in range(2):
                    if advance(x,test,L,rng2,False) is None:
                        break
                else:
                    T=(S*L*((1.-OPT)-test*(x.mean()-OPT))/SIG)**.25
                    out2.append(T-TOPT)
            if len(out2)==2: row.update(step2=np.sqrt(np.mean(np.square(out2))))
            row.update(valid=len(out2))
        out.append(row)
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    opt=ap.parse_args()
    opt.folder.mkdir(exist_ok=True,parents=True)
    jobs=[(seed,amp,home) for seed in range(7101,7141) for amp in (.36,.45,.54) for home in (.7,1.)]
    with ProcessPoolExecutor(5) as pool:
        out=[s for block in pool.map(run,jobs) for s in block]
    t=pd.DataFrame(out)
    t.to_csv(opt.folder/"coupling_finite.csv",index=False)
    print(t.groupby(["amp","home","test"]).step2.agg(["count","median"]).round(4))
    for amp,d in t.groupby("amp"):
        v=d.pivot(index="seed",columns=["home","test"],values="step2").dropna()
        wins=v[0.7]<v[1.]
        print(amp,len(v),wins.all(axis=1).sum(),(wins[.7]&~wins[1.]).sum())
