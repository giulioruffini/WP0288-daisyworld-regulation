"""Switch established populations to new periods and amplitudes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent/"timing/exposure"
sys.path.insert(0, str(TRAIN))
from exposure import grow
from switch import N, L0, OPT, TOPT, distribution, snapshot, update, write_csv

DATA = HERE.parents[1]/"src/daisyworld/data/gray"
P = (4,6,8,10,12,15,18,20,24,30,36,40,60,90,120,180,360)
AMPS = (150,270,360,450,540,630)
WINDOW = 1800
SPECIAL = (8,12,20,30)
LONG = 14400
if not __debug__:
    raise RuntimeError("Enable assertions for the paired tests.")


def seeds(prior):
    with (TRAIN/"data/histories.csv").open() as f:
        source = [r for r in csv.DictReader(f) if int(r["exposure"]) == prior
                  and float(r["amplitude"])==.63 and int(r["steps"])==1380]
    assert len(source)=={30:83,60:98}[prior] and all(int(r["split"]) for r in source)
    return {int(r["seed"]):r for r in source}


def get_start(job):
    prior,s = job
    if prior==30:
        with np.load(DATA/"trajectories.npz") as z:
            a = z[f"gradual_{s}_population"]
            constant = z[f"gradual_{s}_constant"][-1]
    else:
        steps,a = grow(s,.63,prior)
        assert steps==1380
        constant = None
    r = seeds(prior)[s]
    assert a.shape==(N,) and float(r["mean"])==a.mean() and float(r["sd"])==a.std()
    assert distribution(a)[0]>.35
    return s,a,constant


def settings(prior):
    # The first comparisons are scheduled together so they can be checked early.
    first = [(0,0)]+[(m,p) for p in (12,20,8,30,60) for m in (360,630)]
    all_grid = [(m,p) for m in (360,630,270,450,540,150) for p in P]
    return first+([x for x in all_grid if x not in first] if prior==30 else [])


def polarization(a, threshold):
    high = a>=threshold
    n = np.count_nonzero(high)
    if n==0 or n==N:
        return 0.
    light = np.sum(a*high)
    dark = a.sum()-light
    return 2*np.sqrt(n*(N-n))/N*(light/n-dark/(N-n))


def harmonic(v,p):
    if not p:
        return 0.
    v=v[-(len(v)//p)*p:]
    assert len(v)>=p and len(v)%p==0
    return float(2*abs(np.mean((v-v.mean())*np.exp(-2j*np.pi*np.arange(len(v))/p))))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v-TOPT))))


def experiment(job, stream=202, signal=None):
    prior, s, initial, baseline, m, p, end = job
    a = initial.copy()
    rng = np.random.default_rng([288,s,stream])
    if signal is None:
        levels = (L0 + (m/1000)*np.sin(2*np.pi*np.arange(end)/p)
                  if p else np.full(end,L0))
    else:
        levels = signal
    assert (p==0)==(m==0) and len(levels)==end
    scores = np.empty(end)
    records = np.empty((WINDOW,5))
    observations = []
    milestones = [3600] if end==3600 else [3600,end]
    alive = True
    steps = 0
    for target in milestones:
        for i in range(steps,target):
            if not alive:
                break
            before = a.mean() if i>=target-WINDOW else None
            value = update(a,levels[i],rng,True)
            if value is None:
                alive = False
                break
            scores[i]=distribution(a)[0]
            if before is not None:
                records[i-target+WINDOW] = (before,value,polarization(a,.5),
                                              polarization(a,OPT),a.std())
            steps+=1
        stats = dict(prior=prior, seed=s, amplitude=m/1000, period=p,
                     elapsed=target, steps=steps, survived=int(alive),
                     uninterrupted=0, sustained=0, final_split=0, gray=0)
        if alive:
            assert steps==target
            if prior==30 and not p and steps==3600:
                assert np.array_equal(np.histogram(a, bins=100, range=(0,1))[0],baseline)
            last=snapshot(a,steps)
            v=scores[steps-WINDOW:steps]
            albedo,t,pol,alt,spread=records.T
            fixed=TOPT*(levels[steps-WINDOW:steps]/L0)**.25
            stats.update(uninterrupted=int(np.all(scores[:steps]>.35)),
                         sustained=int(np.all(v>.35)), final_split=last["split"],
                         gray=last["returned"], fraction=float(np.mean(v>.35)),
                         valley=float(v.mean()), pol=float(pol.mean()), alt=float(alt.mean()),
                         sd=float(spread.mean()), albedo_amp=harmonic(albedo,p),
                         temp_amp=harmonic(t,p), fixed_amp=harmonic(fixed,p),
                         rmse=rms(t), fixed_rmse=rms(fixed), end_pol=polarization(a,.5),
                         end_sd=last["sd"], end_mean=last["mean"])
        observations.append(stats)
    return observations


def campaign(path,workers,limit=None):
    path.mkdir(exist_ok=True,parents=True)
    started=time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        starts={}
        batches=[]
        for prior in (30,60):
            ids=sorted(seeds(prior))[:limit]
            starts[prior]=list(pool.map(get_start,[(prior,s) for s in ids]))
            batches.extend((prior,m,p) for m,p in settings(prior))
        batches.sort(key=lambda t: 0 if t[0]==30 and t[1:] in settings(60) else
                     1 if t[0]==60 else 2)
        for k,(prior,m,p) in enumerate(batches,1):
            assert not p or WINDOW%p==0
            file=path/f"from{prior}_a{m:03d}_p{p:03d}.csv"
            if file.exists():
                continue
            jobs=[(prior,s,x,c,m,p,3600) for s,x,c in starts[prior]]
            rows=[r for batch in pool.map(experiment,jobs) for r in batch]
            partial=file.with_suffix(".tmp")
            write_csv(partial,rows)
            partial.replace(file)
            cols=[sum(r[key] for r in rows) for key in ("survived","uninterrupted","sustained","gray")]
            print(f"{k}/{len(batches)} {time.monotonic()-started:.1f}s",file.name,*cols,flush=True)
        for m,p in [(0,0)]+[(m,p) for p in SPECIAL for m in (360,630)]:
            file=path/f"extend_a{m:03d}_p{p:03d}.csv"
            if file.exists():
                continue
            jobs=[(30,s,x,c,m,p,LONG) for s,x,c in starts[30]]
            with (path/f"from30_a{m:03d}_p{p:03d}.csv").open() as f:
                short=list(csv.DictReader(f))
            assert len(jobs)==len(short)
            longer=[]
            for (check,row),earlier in zip(pool.map(experiment,jobs),short):
                assert all(str(check.get(key,""))==val for key,val in earlier.items())
                longer.append(row)
            partial=file.with_suffix(".tmp")
            write_csv(partial,longer)
            partial.replace(file)
            print(file.name,"earlier window matched",len(longer),"histories",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    campaign(args.out,args.workers,args.limit)
