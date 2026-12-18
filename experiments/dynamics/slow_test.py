"""Step recovery after seasonal exposure and simultaneous forcing of two regions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import numpy as np
from seasonal import (EVOLVE, ROOT, RATE, S, SIG, CUTOFF, TOPT, L0, OPT,
                      prepare, stats, write_csv)
from finite_seasons import initial, seeds, run as events, SETTINGS
from switch import update
from rechallenge import match_mean
from aggregate import write

WINDOW=1800
U=.05


def step_test(job):
    earlier,x,config=job
    r,a=events((x,config),return_state=True)
    assert all(str(r[k])==v for k,v in earlier.items())
    start,factor=match_mean(a)
    out=[]
    for change in (-.12,.12):
        y=start.copy()
        rng=np.random.default_rng([288,r["seed"],8201])
        new=L0*(1.+change)
        goal=1.-(1.-OPT)*L0/new
        first=None
        for i in range(1,241):
            t=update(y,new,rng,True)
            if t is None:
                break
            if (y.mean()-OPT)/(goal-OPT)>=.63:
                first=i
                break
        out.append(dict(seed=r["seed"],period=r["period"],amp=r["amp"],tau=r["tau"],
                        direction=change,factor=factor,sd=start.std(),elapsed=first))
    return out


def hemisphere(p,m,sign,cells,resolution):
    a,y,kernel,width=prepare(cells,"exposed",7)
    n=WINDOW*resolution
    time=np.arange(2*n)/(2*resolution)
    light=(L0+U*np.sin(2*np.pi*time/p))*(1.+sign*m/L0*np.sin(2*np.pi*time))
    assert np.min(light)>0 and light.flags.c_contiguous
    end=np.zeros_like(y)
    z=np.empty((n,5))
    track=np.empty((2,3))
    count=EVOLVE(len(a),a,y,width,kernel,CUTOFF,WINDOW,0.,0.,2,n,end,z,track,light.ctypes.data)
    assert count==0 and abs(end.sum()-1)<1.e-10
    return z,stats(a,end)


def harmonic(x,period):
    assert WINDOW%period==0
    return 2*abs(np.fft.rfft(x)[WINDOW//period])/len(x)


def compare(case):
    p,m,cells,resolution=case
    v,sv=hemisphere(p,m,1,cells,resolution)
    w,sw=hemisphere(p,m,-1,cells,resolution)
    n=len(v)
    time=np.arange(n)/resolution
    L,A,T=v[:,0:3].T
    l,a,t=w[:,0:3].T
    assert np.max(abs((L+l)/2-L0-U*np.sin(2*np.pi*time/p)))<1.e-12
    fixed=(S*L*(1.-A.mean())/SIG)**.25
    other=(S*l*(1.-a.mean())/SIG)**.25
    globe=((T**4+t**4)/2)**.25
    control=((fixed**4+other**4)/2)**.25
    live=harmonic(globe,p)
    passive=harmonic(control,p)
    year=harmonic(T,1)
    baseline=harmonic(fixed,1)
    row=dict(slow=p,local=m,cells=cells,per_year=resolution,polar_n=sv["pol"],
             polar_s=sw["pol"],split_n=sv["split"],split_s=sw["split"],
             mean=globe.mean(),fixed_mean=control.mean(),slow_amp=live,fixed_amp=passive,
             gain=live/passive,year_amp=year,fixed_year=baseline,
             year_gain=year/baseline if m else None,
             rms=np.sqrt(np.mean((globe-TOPT)**2)),fixed_rms=np.sqrt(np.mean((control-TOPT)**2)),
             min_weight=min(v[:,3].min(),w[:,3].min()),global_year=harmonic(globe,1))
    records=[]
    if p==120 and resolution==64:
        for i in range(n-2*p*resolution,n):
            records.append(dict(local=m,t=time[i]-(WINDOW-2*p),north=T[i],south=t[i],
                                frozen_north=fixed[i],A_north=A[i],A_south=a[i],
                                earth=globe[i],reference=control[i],slow_light=(L[i]+l[i])/2))
    return row,records


def run(folder,workers):
    folder.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(workers) as pool:
        tests=[(p,m,200,64) for p in (120,600) for m in (0.,.15,.36)]
        tests.extend([(120,m,400,128) for m in (0.,.36)])
        summary=[]
        traces=[]
        for row,z in pool.map(compare,tests):
            summary.append(row)
            traces.extend(z)
            print(row["slow"],row["local"],row["cells"],row["polar_n"],row["mean"],
                  row["gain"],row["year_gain"],flush=True)
        write_csv(folder/"regions.csv",summary)
        write(folder/"region_trace.csv.gz",traces)
        with (ROOT/"season_finite.csv").open() as f:
            ref={(int(r["seed"]),float(r["period"]),float(r["amp"]),float(r["tau"])):r
                 for r in csv.DictReader(f)}
        initial_states=list(pool.map(initial,sorted(seeds(30))))
        out=[]
        for config in [x for x in SETTINGS if x[0]==1.]:
            jobs=[(ref[(x[0],*config)],x,config) for x in initial_states]
            rows=[r for pair in pool.map(step_test,jobs) for r in pair]
            out.extend(rows)
            print(config,"first crossings",sum(r["elapsed"] is not None for r in rows),flush=True)
        write_csv(folder/"season_steps.csv",out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=5)
    args=ap.parse_args()
    run(args.out,args.workers)
