"""Follow the exact-gray cohort using the archived forcing and random streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path

import numpy as np

from binary import load_csv
from switch import (AMP, HERE, LENGTH, L0, PERIOD, distribution, trial, update,
                    weather, write_csv)


def jobs(source):
    with np.load(source/"founders.npz") as archive:
        for r in load_csv(source/"founders.csv"):
            h, s = r["arm"], int(r["seed"])
            if r["founder"]!="identical" or h not in ("gradual", "late"):
                continue
            digest=""
            if int(r["complete"]):
                a=archive[f"identical_{h}_{s}_population"]
                digest=hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()
            yield dict(seed=s,history=h,established=int(r["complete"]),
                       assembly_sha=digest,identical=True)


def follow(job):
    status, results, traces, save = trial(job)
    if not results:
        return status, results, traces, save
    s, h = job["seed"], job["history"]
    key=f"{h}_{s}_"
    target=next(r for r in results if r["arm"]=="seasonal")
    a=save[key+"population"].copy()
    # Recover the last weather value exactly with the same discarded draws.
    rng=np.random.default_rng(s)
    rng.standard_normal(len(a))
    last=weather(rng.standard_normal(46*PERIOD),None)[-1]
    err=weather(np.random.default_rng([288,s,201]).standard_normal(LENGTH),last)
    levels=(L0+AMP*np.sin(2*np.pi*np.arange(LENGTH)/PERIOD))*(1+err)
    rng=np.random.default_rng([288,s,202])
    data=[]
    for j in range(target["steps"]+1):
        data.append((distribution(a)[0],np.mean(a<.35),np.mean(a>=.65),a.mean(),a.std()))
        if j<target["steps"]:
            value=update(a,levels[j],rng,True)
            assert value is not None
    if target["complete"]:
        for index, field in enumerate(("score","dark","light","mean","sd")):
            assert data[-1][index]==target[field]
    else:
        assert update(a,levels[target["steps"]],rng,True) is None
    save[key+"extended"]=np.array(data)
    return status,results,traces,save


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path,default=HERE/"data")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    records,results,save=[],[],{}
    with (args.out/"trace.csv.gz").open("xb") as f, gzip.GzipFile(
            filename="",mode="wb",mtime=0,fileobj=f) as stream:
        header=None
        with ProcessPoolExecutor(args.workers) as pool:
            for i,(r,rows,traces,arrays) in enumerate(pool.map(follow,jobs(args.data)),1):
                records.append(r)
                results.extend(rows)
                save.update(arrays)
                for trace in traces:
                    if header is None:
                        header=list(trace)
                        stream.write((",".join(header)+"\n").encode())
                    assert list(trace)==header
                    stream.write((",".join(str(trace[k]) for k in header)+"\n").encode())
                if i%20==0:
                    print(i,"histories",len(results),"interventions",flush=True)
                    write_csv(args.out/"outcomes.csv",results)
    assert len(records)==200 and len(results)==108*7
    write_csv(args.out/"status.csv",records)
    np.savez_compressed(args.out/"trajectories.npz",**save)


if __name__=="__main__":
    main()
