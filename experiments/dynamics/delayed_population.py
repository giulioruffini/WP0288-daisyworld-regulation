"""Continue WP0288 populations using current parents and an earlier environment."""
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from pathlib import Path
import argparse

import numpy as np
from switch_period import HERE, get_start, seeds, polarization
from switch import K, Q, L0, N, D as REPLACE, S, SIG, MUT, TOPT, distribution, snapshot
from evolving_lag import spectrum
from aggregate import write, read

LENGTH=3600


def simulate(job):
    seed,delay=job[:2]
    length=job[2] if len(job)>2 else LENGTH
    mutate=job[3] if len(job)>3 else True
    _,a,reference=get_start((30,seed))
    rng=np.random.default_rng([288,seed,202])
    memory=deque([a.mean()]*delay)
    series=np.empty((length,4))
    checkpoints=[]
    minimum=np.inf
    steps=0
    for i in range(length):
        A=a.mean()
        T=(S*L0*(1.-A)/SIG)**.25
        memory.append(A)
        old=memory.popleft()
        signal=(S*L0*(1.-old)/SIG)**.25
        local=signal+Q*(old-a)
        w=np.maximum(0.,1.-K*(local-TOPT)**2)
        total=w.sum()
        if total<1.e-9:
            break
        minimum=min(minimum,total/N)
        vacated=rng.choice(N,REPLACE,replace=False)
        parents=rng.choice(N,REPLACE,p=w/total)
        noise=rng.normal(0,MUT,REPLACE)
        a[vacated]=np.clip(a[parents]+noise,0,1) if mutate else a[parents]
        # Match the withdrawal clock. Climate is read before replacement,
        # the split and spread after replacement.
        series[i]=T,A,distribution(a)[0],polarization(a,.5)
        steps+=1
        if length>LENGTH and steps%LENGTH==0:
            checkpoints.append((steps,snapshot(a,steps)))
    if delay==0:
        assert steps==LENGTH and np.array_equal(np.histogram(a,100,range=(0,1))[0],reference)
    def summary(steps,end):
        r=dict(seed=seed,delay=delay,steps=steps,completed=1,minimum=minimum)
        t,albedo,valley,pol=series[steps-LENGTH//2:steps].T
        p,power=spectrum(t)
        r.update(meanT=t.mean(),sdT=t.std(),period=p,concentration=power,
                 early=series[:360,0].std(),late=t[-360:].std(),pol=pol.mean(),
                 fraction=np.mean(valley>.35),sustained=int(np.all(valley>.35)),
                 final_split=end["split"],gray=end["returned"],end_sd=end["sd"])
        return r
    if length>LENGTH:
        rows=[summary(n,end) for n,end in checkpoints]
        for r in rows:
            del r["minimum"]
        if steps<length:
            rows.append(dict(seed=seed,delay=delay,steps=steps,completed=0))
        return rows
    r=dict(seed=seed,delay=delay,steps=steps,completed=0,minimum=minimum if steps else None)
    if steps==LENGTH:
        r=summary(steps,snapshot(a,steps))
    return r,series[:steps] if seed==7 else None


def main(args):
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    ref={int(r["seed"]):r for r in read(HERE/"data/storage.csv") if r["tau"]=="1"}
    records=[]
    traces=[]
    with ProcessPoolExecutor(args.workers) as pool:
        if args.extend or args.exact:
            first={int(r["seed"]):r for r in read(folder/"delay_population.csv") if r["delay"]=="3"}
            jobs=[(s,3,4*LENGTH,not args.exact) for s in sorted(seeds(30))]
            for block in pool.map(simulate,jobs):
                r=block[0]
                if not args.exact:
                    assert all(str(v)==first[r["seed"]][k] for k,v in r.items())
                records+=block
            write(folder/("delay_exact.csv" if args.exact else "delay_extended.csv"),records)
            for k in range(1,5):
                q=[r for r in records if r["steps"]==k*LENGTH and r["completed"]]
                print(k*LENGTH,len(q),*[sum(r[key] for r in q) for key in
                      ("final_split","gray","sustained")],flush=True)
            return
        for D in (0,2,3,4):
            block=list(pool.map(simulate,[(s,D) for s in sorted(seeds(30))]))
            rows=[r for r,_ in block]
            records+=rows
            if D==0:
                for r in rows:
                    for k in ("meanT","sdT","period","pol","fraction","gray"):
                        assert float(ref[r["seed"]][k])==r[k]
            for r,trace in block:
                if trace is not None:
                    traces.extend(dict(delay=D,seed=r["seed"],t=j,T=T,A=A,valley=v,pol=pol)
                                  for j,(T,A,v,pol) in enumerate(trace))
            print(D,*[sum(r.get(k,0) for r in rows) for k in
                      ("completed","final_split","gray","sustained")],flush=True)
            write(folder/"delay_population.csv",records)
            write(folder/"delay_trace.csv.gz",traces)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=HERE/"data")
    ap.add_argument("--workers",type=int,default=4)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--extend",action="store_true")
    group.add_argument("--exact",action="store_true")
    main(ap.parse_args())
