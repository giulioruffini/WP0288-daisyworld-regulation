"""Independent replay using the earlier implementation of births and peak scoring.

Check the acquisition and switch examples against the recorded last states.
Test every phase of the last cycle, including the boundary used in the paper.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE/"data"
sys.path.insert(0,str(HERE.parent/"timing"))
from verify_history import A0, replace, rng, DATA as ORIGINAL
from exposure.verify import split


def test(a, seed):
    p = a.copy()
    draws = rng([288,seed,52088])
    for _ in range(10):
        if replace(p,1.26,draws,False) is None:
            return dict(measured=0,passed=0)
    squared=np.zeros(3)
    for scale in (.88,1.12):
        v = p.copy()
        draws = rng([288,seed,52089])
        for i in range(3):
            temp = replace(v,1.26*scale,draws,False)
            if temp is None:
                return dict(measured=0,passed=0)
            squared[i]+=(temp-295.5)**2/2
    return dict(measured=1, initial=np.sqrt(squared[0]), after=np.sqrt(squared[2]),
                passed=int(4*squared[2]<=squared[0]))


def replay(job):
    seed,period=job
    if period==5:
        a=np.full(8000,A0)
        draws=rng(seed)
        draws.normal(A0,.02,8000)
        draws.normal(size=1380)
        length,amp=1380,.28
    else:
        with np.load(ORIGINAL/"trajectories.npz") as z:
            a=z[f"gradual_{seed}_population"]
        draws=rng([288,seed,6202])
        length,amp=3600,.36
    results=[]
    for j in range(length):
        level=1.26+amp*np.sin(2*np.pi*j/period)
        if replace(a,level,draws) is None:
            return [dict(seed=seed,period=period,steps=j,phase=-1)]
        if j>=length-period or (period==5 and j==719):
            results.append(dict(seed=seed,period=period,steps=j+1,phase=(j+1)%period,
                                split=split(a),sd=a.std(),mean=a.mean(),**test(a,seed)))
    return results


def compare(actual,reference):
    u=actual.set_index('seed').sort_index()
    v=reference.set_index('seed').sort_index()
    assert u.index.equals(v.index) and u.index.is_unique
    for field in ('sd','mean','initial','after','split','passed'):
        np.testing.assert_allclose(u[field],v[field],rtol=0,atol=1.e-10)


def check(df):
    base=pd.read_csv(DATA/"gray_phase.csv",float_precision='round_trip')
    ref=pd.read_csv(DATA/"history_test.csv",float_precision='round_trip')
    for t in (720,1380):
        compare(df.query("period==5 and steps==@t"),
                base.query("seed<=106 and period==5 and steps==@t"))
    for p in (12,30):
        orig=ref.query("arm=='exposed' and amplitude==0.36 and period==@p")
        ordered=df.query('period==@p and phase<=0').sort_values('seed')
        np.testing.assert_array_equal(ordered.steps,orig.sort_values('seed').steps)
        compare(df.query("period==@p and steps==3600"),
                orig.query('survived==1').rename(columns=dict(end_sd='sd',end_mean='mean',
                                                             final_split='split')))
    good=df.query('phase>=0 and steps!=720')
    assert all(len(group)==period for (_,period),group in good.groupby(['seed','period']))
    print("Every same-phase endpoint matches the independent replay.")
    for p,frame in good.groupby('period'):
        v=frame.groupby('phase')[['split','measured','passed']].sum()
        print(p, "completed",frame.seed.nunique(),"range across phases",v.min().to_dict(),v.max().to_dict())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.check:
        result=pd.read_csv(args.file,float_precision='round_trip')
    else:
        if args.file.exists():
            raise FileExistsError("Use a new path.")
        a=pd.read_csv(DATA/"history_test.csv")
        jobs=[(s,5) for s in range(7,107)]
        jobs+=[(s,p) for p in (12,30) for s in sorted(a.seed.unique())]
        with ProcessPoolExecutor(args.workers) as pool:
            result=pd.DataFrame([r for g in pool.map(replay,jobs) for r in g])
        result.to_csv(args.file,index=False)
    check(result)
