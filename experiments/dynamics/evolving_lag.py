"""Start the full evolving distributions at the constant-light switch with thermal storage."""
import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from switch_period import HERE, get_start, seeds, polarization
from switch import K, Q, L0, N, D, S, SIG, MUT, TOPT, distribution, snapshot, write_csv

SETTINGS = [(1,0),(12,0),(20,0),(30,0),(60,0),(30,1)]
LENGTH = 3600


def radiative(a):
    return (S*L0*(1.-a)/SIG)**.25


def spectrum(x):
    v=np.abs(np.fft.rfft((x-x.mean())*np.hanning(len(x))))**2
    v[0]=0
    if not v.sum() or x.std()<1.e-8:
        return 0.,0.
    k=v.argmax()
    return len(x)/k,v[max(0,k-2):k+3].sum()/v.sum()


def simulate(job):
    seed,tau,reset=job
    _,a,reference=get_start((30,seed))
    rng=np.random.default_rng([288,seed,202])
    A=a.mean()
    T=TOPT if reset else radiative(A)
    initial=T
    trace=np.empty((LENGTH,4))
    steps=0
    for i in range(LENGTH):
        local=T+Q*(A-a)
        w=np.maximum(0.,1-K*(local-TOPT)**2)
        total=w.sum()
        if total<1.e-9:
            break
        deaths=rng.choice(N,D,replace=False)
        parents=rng.choice(N,D,p=w/total)
        noise=rng.normal(0,MUT,D)
        a[deaths]=np.clip(a[parents]+noise,0,1)
        trace[i] = T,A,distribution(a)[0],polarization(a,.5)
        A=a.mean()
        equilibrium=radiative(A)
        T=equilibrium if tau==1 else T+(equilibrium-T)/tau
        steps+=1
    row=dict(seed=seed,tau=tau,reset=reset,T0=initial,steps=steps,alive=int(steps==LENGTH))
    if tau==1:
        assert steps==3600 and np.array_equal(np.histogram(a,bins=100,range=(0,1))[0],reference)
    if steps==LENGTH:
        t,albedo,valley,pol=trace[LENGTH//2:].T
        period,concentration=spectrum(t)
        last=snapshot(a,steps)
        row.update(meanT=t.mean(),sdT=t.std(),sdA=albedo.std(),early=trace[:360,0].std(),
                   late=t[-360:].std(),period=period,concentration=concentration,
                   pol=pol.mean(),uninterrupted=int(np.all(trace[:,2]>.35)),
                   sustained=int(np.all(valley>.35)),fraction=np.mean(valley>.35),
                   final_split=last["split"],gray=last["returned"],end_sd=last["sd"])
    return row,trace[:steps] if seed==7 else None


def run(folder,workers):
    folder.mkdir(parents=True,exist_ok=True)
    stats=[]
    sample=[]
    with ProcessPoolExecutor(workers) as pool:
        for tau,reset in SETTINGS:
            result=list(pool.map(simulate,[(s,tau,reset) for s in sorted(seeds(30))]))
            rows=[r for r,z in result]
            stats+=rows
            print(tau,reset,*[sum(r.get(k,0) for r in rows) for k in
                              ("alive","sustained","final_split","gray")],flush=True)
            for r,z in result:
                if z is None:
                    continue
                for i,(t,a,d,p) in enumerate(z):
                    sample.append(dict(tau=tau,reset=reset,t=i,T=t,A=a,valley=d,pol=p))
    write_csv(folder/"storage.csv",stats)
    with (folder/"storage_trace.csv.gz").open("wb") as file:
        with gzip.GzipFile(fileobj=file,mode="wb",filename="",mtime=0) as f:
            f.write((",".join(sample[0])+"\n").encode())
            for record in sample:
                f.write((",".join(map(str,record.values()))+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=HERE/"data")
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    run(args.out,args.workers)
