"""Test one inherited shade at founding and score the pattern at every step."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from binary import load_csv
import exposure_inputs as inputs
from switch import (AMP, HERE, LENGTH, L0, N, OPT, PERIOD, Q, distribution,
                    snapshot, update, weather, write_csv)

ARMS = ("gradual", "late", "no_mutation", "no_local", "clamped", "weather")
PLATEAU = 28*PERIOD
TOTAL = 46*PERIOD


def evolve(seed, arm, archived):
    rng = np.random.default_rng(seed)
    a = np.clip(inputs.initial_shades(rng, OPT, N),0,1)
    if not archived:
        a.fill(OPT)
    delay = 14*PERIOD if arm=="late" else 0
    t = np.arange(TOTAL)
    amp = (0. if arm=="weather" else AMP)*np.clip((t-delay)/(PLATEAU-delay),0,1)
    err = weather(rng.normal(0,1,TOTAL),None)
    L = (L0 + amp * inputs.sine()) * (1 + err)
    rng = inputs.Mutations(rng, seed)
    score, records = [], []
    for j, level in enumerate(L):
        if j%PERIOD==0:
            records.append(np.histogram(a, bins=100, range=(0,1))[0])
        if j>=PLATEAU:
            score.append(distribution(a)[0])
        value = update(a,level,rng,arm!="no_mutation",
                       offset=0. if arm=="no_local" else Q,clamp=arm=="clamped")
        if value is None:
            return None, j, err[-1], score, records
    records.append(np.histogram(a, bins=100, range=(0,1))[0])
    score.append(distribution(a)[0])
    return a, TOTAL, err[-1], score, records


def follow(seed, a, err):
    rng = np.random.default_rng([288,seed,202])
    eta = weather(np.random.default_rng([288,seed,201]).standard_normal(LENGTH),err)
    levels = (L0+AMP*np.sin(2*np.pi*np.arange(LENGTH)/PERIOD))*(1+eta)
    scores = []
    x = a.copy()
    for j, level in enumerate(levels):
        scores.append(distribution(x)[0])
        if update(x,level,rng,True) is None:
            return j,scores
    scores.append(distribution(x)[0])
    return LENGTH,scores


def characterize(s):
    v=np.asarray(s)
    return dict(observations=len(s), above=int((v>.35).sum()),
                min_score=float(v.min()) if len(s) else "",
                all_split=int(bool(s) and np.all(v>.35)))


def trial(job):
    seed, archived, arm, prior, extension = job
    a, steps, err, scores, records = evolve(seed,arm,archived)
    base=dict(seed=seed,founder="narrow" if archived else "identical",arm=arm)
    ident=f"{base['founder']}_{arm}_{seed}_"
    row=dict(**base,steps=steps,complete=int(a is not None),**characterize(scores))
    arrays={}
    if archived:
        assert int(prior["steps"])==steps
    if a is not None:
        row.update(snapshot(a,steps))
        if archived:
            assert hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()==prior["sha256"]
            end, extra=follow(seed,a,err)
            assert end==int(extension["steps"])
            if end==LENGTH:
                assert float(extension["score"])==extra[-1]
            row.update(extra_steps=end,**{"extra_"+k:v for k,v in characterize(extra).items()})
            arrays[ident+"extra"]=np.array(extra)
        else:
            arrays[ident+"population"]=a
    if not archived:
        arrays[ident+"hist"]=np.array(records,dtype=np.uint16)
    arrays[ident+"scores"]=np.array(scores)
    return row,arrays


def jobs(data):
    for seed in range(7,107):
        for arm in ARMS:
            yield seed,False,arm,None,None
    lookup={(int(r["seed"]),r["history"]):r for r in load_csv(data/"outcomes.csv")
            if r["arm"]=="seasonal"}
    for r in load_csv(data/"status.csv"):
        key=int(r["seed"]),r["history"]
        yield key[0],True,key[1],r,lookup.get(key)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path,default=HERE/"data")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    records,archive=[],{}
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(r,a) in enumerate(pool.map(trial,jobs(args.data)),1):
            records.append(r)
            archive.update(a)
            if i%100==0:
                print(i, "starts", flush=True)
                write_csv(args.out/"founders.csv",records)
    assert len(records)==800
    np.savez_compressed(args.out/"founders.npz",**archive)
    for founder, arm in dict.fromkeys((r["founder"],r["arm"]) for r in records):
        x=[r for r in records if r["founder"]==founder and r["arm"]==arm and r["complete"]]
        print(founder,arm,len(x),sum(r["split"] for r in x),sum(r["all_split"] for r in x),
              sum(r.get("extra_steps")==LENGTH and r["extra_all_split"] for r in x))


if __name__=="__main__":
    main()
