"""Replay each exposure and both challenge directions without loading the simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
import statistics
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verify_history import A0, adjusted, noise, replace, rng


def equal(x, field):
    assert math.isclose(x, float(field), rel_tol=0, abs_tol=1.e-10), (x,field)


def split(a):
    counts, _ = np.histogram(a, bins=np.linspace(0.,1.,31))
    freqs = np.pad(counts.astype(float), 1, mode="edge")
    y = (freqs[:-2] + 2*freqs[1:-1] + freqs[2:])/4
    peaks = sorted((i for i in range(len(y)) if (not i or y[i]>y[i-1])
                    and (i==len(y)-1 or y[i]>=y[i+1]) and y[i]>.05*max(y)),
                   key=lambda i:-y[i])
    if len(peaks)<2:
        return 0
    i,j = sorted(peaks[:2])
    return int(min(y[i:j+1]) < .65*min(y[i],y[j]))


def verify(job):
    row, tests = job
    seed = int(row["seed"])
    period = int(row["exposure"])
    strength = float(row["amplitude"])
    stream = rng(seed)
    stream.standard_normal(8000)
    perturbation = noise(stream.standard_normal(1380))
    a = np.repeat(A0,8000)
    t = np.arange(1380)
    prescribed = 1.26 + np.sin(2*np.pi*t/period) * (strength*np.minimum(1,t/840))
    for j,value in enumerate(prescribed*(1+perturbation)):
        if replace(a,value,stream) is None:
            assert j == int(row["steps"]) and not tests and row["prepared"]=="0"
            return 0,0
    assert int(row["steps"])==1380
    equal(a.mean(), row["mean"])
    equal(a.std(), row["sd"])
    assert split(a)==int(row["split"])
    prep = rng([288,seed,202])
    for _ in range(3):
        if replace(a, 1.26, prep) is None:
            assert not tests and row["prepared"]=="0"
            return 1,0
    equal(a.mean(),row["initial"])
    corrected = adjusted(a)
    equal(corrected.mean(),A0)
    equal(corrected.std(),row["adjusted_sd"])
    equal(corrected.std()/a.std(),row["shrink"])
    assert {(int(r["matched"]),int(r["test"])) for r in tests}=={
        (m,p) for m in (0,1) for p in (20,30,60)}
    assert len(tests)==6 and row["prepared"]=="1"
    for r in tests:
        p = int(r["test"])
        all_errors, late_errors = [], []
        for sign in (-1,1):
            x = (a if r["matched"]=="0" else corrected).copy()
            resampling = rng([288,seed,5011])
            for i,phase in enumerate(2*np.pi*np.arange(240)/p):
                level = 1.26*(1+sign*.12*np.sin(phase))
                temperature = replace(x,level,resampling,False)
                if temperature is None:
                    break
                error = (temperature-295.5)**2
                all_errors.append(error)
                if i>=120:
                    late_errors.append(error)
        assert len(all_errors)==int(r["count"])
        if len(all_errors)==480:
            equal(math.sqrt(statistics.fmean(all_errors)),r["error"])
            equal(math.sqrt(statistics.fmean(late_errors)),r["last"])
        else:
            assert not r["error"] and not r["last"]
    return 1,len(tests)


def key(r):
    return int(r["seed"]),float(r["amplitude"]),int(r["exposure"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the paired tests.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with (args.folder/"histories.csv").open() as f:
        histories = list(csv.DictReader(f))
    groups = {key(r):[] for r in histories}
    with (args.folder/"challenges.csv").open() as f:
        for record in csv.DictReader(f):
            groups[key(record)].append(record)
    assert len(histories)==len(groups)==600
    assert set(groups)=={(s,a,p) for s in range(7,107) for a in (.36,.63) for p in (20,30,60)}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(r,groups[key(r)]) for r in histories]
        results = []
        for i,pair in enumerate(pool.map(verify,jobs),1):
            results.append(pair)
            if i%100==0:
                print(i,"histories verified",flush=True)
    total,checked = np.sum(results,axis=0)
    print(total,"completed histories and",checked,"challenges checked in both directions")
