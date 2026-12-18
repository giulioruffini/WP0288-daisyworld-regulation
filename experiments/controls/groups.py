"""Reproduce the ordered holds. Remove the middle on contemporaneous copies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import sys
import numpy as np
from replay import HERE,sw,evaluate,simulate
sys.path.insert(0,str(HERE.parent/"checks"/"dwell_states"))
import study

def count(a,bins):
    sizes=np.histogram(a,bins,(0.,1.))[0]
    return len(study.present(sizes))

def cut(a):
    """Retain exactly three well-resolved groups with no extra peak."""
    h,edges=np.histogram(a,40,(0.,1.))
    peaks,troughs,_=study.groups(h)
    if len(peaks)!=3 or len(study.present(h))!=3:return None
    lo,hi=edges[np.array(troughs)+1]
    return a[a<lo],a[(a>=lo)&(a<hi)],a[a>=hi]

def without_middle(parts):
    """Retain the outer sites and use their two means for the new sites.
    Adjust the higher shade downward to compensate for an integer count.
    """
    low,middle,high=parts
    x,y=low.mean(),high.mean()
    m=len(middle)
    nh=int(np.ceil(m*(middle.mean()-x)/(y-x)))
    assert 0<nh<=m
    z=(middle.sum()-(m-nh)*x)/nh
    assert x<z<=y+1.e-12
    return np.concatenate([low,high,np.full(m-nh,x),np.full(nh,z)])

def moment_pair(a):
    """Two-point distribution with the original mean and variance.
    Round the ideal weight for matching skewness to an admissible site count.
    """
    mu=a.mean()
    u=a-mu
    v=np.mean(u*u)
    slope=np.mean(u*u*u)/v
    upper=.5*(slope+np.sqrt(slope*slope+4*v))
    lower=slope-upper
    fraction=upper/(upper-lower)
    n=len(a)
    kmin=int(np.ceil(n*v/(v+mu*mu)))
    kmax=int(np.floor(n*(1-mu)**2/(v+(1-mu)**2)))
    assert 0<kmin<=kmax<n
    k=min(max(round(n*fraction),kmin),kmax)
    b=np.concatenate([np.full(k,mu-np.sqrt(v*(n-k)/k)),
                      np.full(n-k,mu+np.sqrt(v*k/(n-k)))])
    assert abs(b.var()-a.var())<1.e-12
    return b

def intervene(pop,L,seed,phase,n):
    groups=cut(pop)
    if groups is None:return []
    x,y,z=groups
    out=[]
    for arm,a in (("intact",pop),("outer",without_middle(groups)),
                  ("pair",moment_pair(pop))):
        assert len(a)==sw.N and abs(a.mean()-pop.mean())<1.e-12 and 0<=a.min()<=a.max()<=1
        a=np.sort(a)
        u=a-a.mean()
        temp=(sw.S*L[0]*(1-a.mean())/sw.SIG)**.25
        w=np.maximum(0.,1-sw.K*(temp-sw.TOPT-sw.Q*u)**2)
        r=dict(levels=n,seed=seed,phase=phase,arm=arm,
               mid_share=len(y)/len(a),mid_mean=y.mean(),
               low_mean=x.mean(),high_mean=z.mean(),groups=count(a,40),
               mu=a.mean(),variance=np.mean(u*u),third=np.mean(u*u*u),
               weight=w.mean(),T=temp,light=L[0])
        probe=evaluate(a,seed+2000)
        for k in ("initial","two","measured","rapid"):
            r["test_"+k]=probe[k]
        rng=np.random.default_rng([288,7017,seed,phase,n])
        b=simulate(a,L,rng,seed+2000,tail=len(L),mutation=False)
        out.append(dict(**r,**{k:b[k] for k in ("rms","fixed_rms","missed","strict","longest")}))
    return out

def run(job):
    n,amp,noisy,seed=job
    shape=study.staircase_fixed(n,60)[0]
    assert len(shape)==60
    length=92*60
    k0=80*60
    levels=sw.L0+np.minimum(1.,np.arange(length)//60/28)*amp*np.tile(shape,92)
    if noisy:
        err=sw.weather(np.random.default_rng([288,717,seed]).normal(size=length),None)
        levels*=1+err
    rng=np.random.default_rng(2000+seed)
    x=np.full(sw.N,sw.OPT)
    checks=amp==.63 and not noisy
    hist={b:[] for b in (30,40,60)}
    candidates={}
    missed=[]
    trace=[]
    for j,L in enumerate(levels):
        if j>=k0:
            for bins in hist:
                if bins==40 or (j-k0)%5==0:
                    hist[bins].append(count(x,bins))
            if checks and j<k0+60 and j%10==0:candidates[j]=x.copy()
        temp=sw.update(x,L,rng,True)
        if temp is None:
            missed.append(j)
            temp=(sw.S*L*(1-x.mean())/sw.SIG)**.25
        if j>=k0:trace.append(temp)
    row=dict(levels=n,amplitude=amp,noisy=noisy,seed=seed,original=int(seed<16),
             missed=len(missed),tail_misses=sum(j>=k0 for j in missed),strict=int(not missed),
             rms=np.mean((np.array(trace)-sw.TOPT)**2)**.5,**evaluate(x,2000+seed))
    for bins,h in hist.items():
        row["mode"+str(bins)]=int(np.argmax(np.bincount(h)))
        row["three"+str(bins)]=h.count(3)/len(h)
        row["atleast"+str(bins)]=np.mean(np.asarray(h)>=3)
    copies=[]
    if not missed:
        for j,a in candidates.items():
            copies.extend(intervene(a,levels[j:j+60],seed,j-k0,n))
    return row,copies

def jobs():
    # Keep the original runs distinct from the fresh confirmations.
    return ([(n,.63,0,s) for s in range(40) for n in (2,3)]+
            [(n,a,e,s) for s in range(16) for n in (2,3)
             for a in (.36,.45,.50,.63) for e in (0,1) if (a,e)!=(.63,0)])

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    files=[args.folder/q for q in ("groups.csv","removal.csv")]
    if any(f.exists() for f in files):raise FileExistsError("Use a new folder")
    args.folder.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    rows=[]; probes=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(r,b) in enumerate(pool.map(run,jobs()),1):
            rows.append(r); probes.extend(b)
            if i%16==0 or i==1:
                print(i,"histories,",len(probes),"copies,",round(time.monotonic()-t,1),"s",flush=True)
    sw.write_csv(files[0],rows)
    sw.write_csv(files[1],probes)
