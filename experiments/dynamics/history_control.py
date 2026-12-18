"""Paired continuations from four histories with new shared future draws."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time

import numpy as np
from switch_period import SPECIAL, N, L0, OPT, seeds, get_start, update, snapshot, experiment, write_csv
from rechallenge import match_mean

ARMS = ("exposed","withdrawn","matched","founder")
STREAM = 6202


def starts(seed):
    _,original,expected = get_start((30,seed))
    withdrawn = original.copy()
    rng = np.random.default_rng([288,seed,202])
    for _ in range(3600):
        temp = update(withdrawn,L0,rng,True)
        assert temp is not None
    assert np.array_equal(np.histogram(withdrawn,bins=100,range=(0,1))[0],expected)
    assert snapshot(withdrawn,3600)["returned"]
    matched,_ = match_mean(original)
    return seed, dict(zip(ARMS, (original,withdrawn,matched,np.full(N,OPT))))


def replay(job):
    (seed,history),m,p = job
    rows=[]
    for arm,a in history.items():
        obs, = experiment((30,seed,a,None,m,p,3600),stream=STREAM)
        rows.append(dict(arm=arm,start_mean=float(a.mean()),start_sd=float(a.std()),**obs))
    return rows


def run(folder, workers):
    folder.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        initial=list(pool.map(starts,sorted(seeds(30))))
        for p in (12,20,8,30):
            assert p in SPECIAL
            for m in (360,630):
                file=folder/f"control_a{m}_p{p:03d}.csv"
                if file.exists():
                    continue
                rows=[r for group in pool.map(replay,[(x,m,p) for x in initial]) for r in group]
                tmp=file.with_suffix(".tmp")
                write_csv(tmp,rows)
                tmp.replace(file)
                sizes = [sum(r["survived"] for r in rows if r["arm"]==arm) for arm in ARMS]
                print(f"{time.monotonic()-t0:.1f}s",file.name,*sizes,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    run(args.out,args.workers)
