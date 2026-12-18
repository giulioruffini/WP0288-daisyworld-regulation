"""Resolve the boundary at short periods after the coarse survey."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from switch_period import seeds, get_start, L0, experiment, write_csv


def waveform(prior,p,m,gradual,shift,end=3600):
    t = np.arange(end)
    if gradual:
        # Exact integral of a linear change in frequency over 1200 updates.
        u=np.minimum(t,1200.)
        phase=u/prior+.5*u*u*(1./p-1./prior)/1200.+(t-u)/p
        return L0+(m/1000)*np.sin(2*np.pi*phase)
    if shift:
        return L0+(m/1000)*np.sin(2*np.pi*t/p+shift*np.pi/2.)
    return None


def replay(job):
    prior,(s,a,c),p,m,gradual,shift=job
    wave=waveform(prior,p,m,gradual,shift)
    obs,=experiment((prior,s,a,c,m,p,3600),signal=wave)
    return dict(gradual=gradual,quarters=shift,**obs)


def settings():
    for p in (26,25,27,28,29,24,30):
        for prior in (30,60):
            yield prior,p,630,0,0
    for shift in range(1,4):
        yield 30,12,360,0,shift
    for p in (24,20,25,26,27,30):
        for prior in (30,60):
            yield prior,p,630,1,0


def run(folder,workers):
    folder.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        initial={k:list(pool.map(get_start,[(k,s) for s in sorted(seeds(k))]))
                 for k in (30,60)}
        for prior,p,m,g,shift in settings():
            file=folder/f"fine{prior}_p{p:02d}_g{g}_s{shift}.csv"
            if file.exists():
                continue
            rows=list(pool.map(replay,[(prior,x,p,m,g,shift) for x in initial[prior]]))
            tmp=file.with_suffix(".tmp")
            write_csv(tmp,rows)
            tmp.replace(file)
            cols=[sum(r[key] for r in rows) for key in ("survived","uninterrupted","sustained","gray")]
            print(f"{time.monotonic()-t0:.1f}s",file.name,*cols,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    run(args.out,args.workers)
