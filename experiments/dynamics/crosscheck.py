"""Independent continuations using the previous replay, a different histogram and an FFT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from pathlib import Path
import math
import sys
import numpy as np

HERE=Path(__file__).parent.resolve()
OLDER=HERE.parent/"timing"
sys.path.insert(0,str(OLDER))
from verify_history import A0, replace, adjusted, noise, rng
from exposure.verify import split


def close(a,b):
    if not math.isclose(a,float(b),abs_tol=1.e-10,rel_tol=1.e-10):
        raise AssertionError((a,b))


def startup(seed,period):
    stream=rng(seed)
    stream.standard_normal(8000)
    perturbation=noise(stream.standard_normal(1380))
    a=np.full(8000,A0)
    t=np.arange(1380)
    light=1.26+np.sin(2*np.pi*t/period)*(.63*np.minimum(1,t/840))
    for value in light*(1+perturbation):
        assert replace(a,value,stream) is not None
    return a


def pol(a,threshold):
    # Compute the variance of the conditional means directly.
    m=a.mean()
    left=a[a<threshold]
    right=a[a>=threshold]
    if len(left)==0 or len(right)==0:
        return 0.
    return 2*math.sqrt((len(left)*(left.mean()-m)**2+len(right)*(right.mean()-m)**2)/len(a))


def check_one(row):
    seed=int(row["seed"])
    p=int(row["period"])
    m=float(row["amplitude"])
    n=int(row["elapsed"])
    prior=int(row["prior"])
    x=startup(seed,prior)
    arm=row.get("arm")
    if arm=="matched":
        x=adjusted(x)
    elif arm=="withdrawn":
        r=rng([288,seed,202])
        for _ in range(3600):
            assert replace(x,1.26,r) is not None
    elif arm=="founder":
        x.fill(A0)
    t=np.arange(n)
    if row.get("gradual")=="1":
        u=np.minimum(t,1200.)
        phi=u/prior+.5*u*u*(1./p-1./prior)/1200.+(t-u)/p
        light=1.26+m*np.sin(2*np.pi*phi)
    else:
        phase=int(row.get("quarters",0))*np.pi/2
        light=np.full(n,1.26) if not p else 1.26+m*np.sin(2*np.pi*t/p+phase)
    r=rng([288,seed,6202 if arm else 202])
    peaks=[]
    data=[]
    for j,value in enumerate(light):
        a=x.mean()
        temp=replace(x,value,r)
        if temp is None:
            assert int(row["steps"])==j and row["survived"]=="0"
            return "failure"
        peaks.append(split(x))
        if j>=n-1800:
            data.append([a,temp,pol(x,.5),pol(x,A0),x.std()])
    assert int(row["steps"])==n and row["survived"]=="1"
    albedo,tmp,polar,alt,sigma=np.array(data).T
    for name,val in dict(pol=polar.mean(),alt=alt.mean(),sd=sigma.mean(),
                         rmse=np.linalg.norm(tmp-295.5)/np.sqrt(len(tmp)),
                         fraction=np.mean(peaks[-1800:]),final_split=peaks[-1],
                         sustained=int(all(peaks[-1800:])),uninterrupted=int(all(peaks)),
                         end_sd=x.std(),end_mean=x.mean()).items():
        close(val,row[name])
    if p:
        span=p*(1800//p)
        for name,v in (("albedo_amp",albedo),("temp_amp",tmp)):
            close(2*abs(np.fft.rfft(v[-span:])[span//p])/span,row[name])
    is_gray=not peaks[-1] and abs(x.mean()-A0)<=.02 and np.count_nonzero(abs(x-A0)<=.10)>=5600
    assert int(row["gray"])==int(is_gray)
    return "completed"


def records(path):
    with gzip.open(path,"rt") as f:
        return list(csv.DictReader(f))


def samples(folder,kind):
    rows=records(folder/f"{kind}.csv.gz")
    # Sample by condition before inspecting the independent replay. Include
    # every paired history in the primary P=12, a=0.36 comparison if requested.
    sets={}
    for r in rows:
        key=tuple(r.get(k) for k in ("prior","period","amplitude","elapsed",
                                     "arm","gradual","quarters"))
        sets.setdefault(key,[]).append(r)
    for k,batch in sets.items():
        prior,p,a,n=map(float,k[:4])
        if kind=="switch":
            if a not in (0.,.36,.63) or p not in (0,8,12,20,24,30,60,120):
                continue
        if kind=="control" and (a!=.36 or p not in (8,12,20)):
            continue
        if kind=="fine" and p not in (12,24,25,26,30):
            continue
        for outcome in ("1","0"):
            subset=[r for r in batch if r["survived"]==outcome]
            if subset:
                yield subset[len(subset)//2]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to check this replay.")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=HERE/"data")
    ap.add_argument("--only",nargs="*",default=["switch","control","fine","duration","ramp_duration"])
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for kind in args.only:
            cases=list(samples(args.data,kind))
            results=list(pool.map(check_one,cases))
            print(kind,len(results),results.count("completed"),"completions and",
                  results.count("failure"),"stops checked",flush=True)
